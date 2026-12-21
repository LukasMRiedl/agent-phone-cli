package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"

	mc "github.com/purpshell/meowcaller"
)

// frame is one message on the bridge pipes: 'A' PCM16 LE 16 kHz audio or 'E' JSON event.
type frame struct {
	kind byte
	data []byte
}

func encode(kind byte, data []byte) []byte {
	out := make([]byte, 5+len(data))
	out[0] = kind
	binary.BigEndian.PutUint32(out[1:5], uint32(len(data)))
	copy(out[5:], data)
	return out
}

// bridge is one bridge.py process. Its output is read until it exits; after a call it
// still writes the note, so it is never killed once ready.
type bridge struct {
	cmd    *exec.Cmd
	msgs   chan frame
	exited chan struct{} // closed when the process has ended its output
	mu     sync.Mutex
	closed bool
	input  chan []byte
}

// bridgeCommand runs bridge.py from the directory of this program.
func bridgeCommand(args ...string) (*exec.Cmd, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return nil, err
	}
	dir := filepath.Dir(exe)
	args = append([]string{"-I", filepath.Join(dir, "bridge.py")}, args...)
	return exec.Command(filepath.Join(dir, ".venv", "bin", "python"), args...), nil
}

// checkBridge finds a broken Python environment or config.json at startup instead of on the first call.
func checkBridge() error {
	cmd, err := bridgeCommand("--check")
	if err != nil {
		return err
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("bridge.py --check: %w\n%s", err, out)
	}
	return nil
}

func startBridge(direction, reason string) (*bridge, error) {
	cmd, err := bridgeCommand("--direction", direction, "--reason", reason)
	if err != nil {
		return nil, err
	}
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	b := &bridge{cmd: cmd, msgs: make(chan frame, 64), exited: make(chan struct{}), input: make(chan []byte, 64)}
	go func() {
		for data := range b.input {
			stdin.Write(data) // after the bridge stops reading, the rest is discarded
		}
		stdin.Close()
	}()
	go func() {
		r := bufio.NewReader(stdout)
		header := make([]byte, 5)
		for {
			if _, err := io.ReadFull(r, header); err != nil {
				break
			}
			data := make([]byte, binary.BigEndian.Uint32(header[1:]))
			if _, err := io.ReadFull(r, data); err != nil {
				break
			}
			b.msgs <- frame{header[0], data}
		}
		close(b.exited)
		close(b.msgs)
		if err := cmd.Wait(); err != nil {
			fmt.Fprintln(os.Stderr, "bridge exited:", err)
		}
	}()
	return b, nil
}

func (b *bridge) send(data []byte, wait bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return
	}
	if wait {
		b.input <- data
		return
	}
	select {
	case b.input <- data:
	default: // the bridge is behind; drop caller audio rather than block the call
	}
}

func (b *bridge) event(e map[string]string) {
	data, _ := json.Marshal(e)
	b.send(encode('E', data), true)
}

func (b *bridge) audio(samples []float32) {
	pcm := make([]byte, 2*len(samples))
	for i, v := range samples {
		binary.LittleEndian.PutUint16(pcm[2*i:], uint16(int16(math.Max(-1, math.Min(1, float64(v)))*32767)))
	}
	b.send(encode('A', pcm), false)
}

func (b *bridge) waitReady(timeout time.Duration) error {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for {
		select {
		case f, ok := <-b.msgs:
			if !ok {
				return errors.New("the Gemini bridge exited early")
			}
			var e map[string]string
			if f.kind != 'E' || json.Unmarshal(f.data, &e) != nil {
				continue
			}
			switch e["event"] {
			case "ready":
				return nil
			case "failed":
				return errors.New(e["error"])
			}
		case <-timer.C:
			return errors.New("Gemini was not ready in time")
		}
	}
}

// end tells the bridge the call is over and keeps draining its output while it writes the note.
func (b *bridge) end(reason string) {
	b.event(map[string]string{"event": "ended", "reason": reason})
	b.mu.Lock()
	if !b.closed {
		b.closed = true
		close(b.input)
	}
	b.mu.Unlock()
	go func() {
		for range b.msgs {
		}
	}()
}

// stop ends a bridge that never became ready.
func (b *bridge) stop() {
	if b == nil {
		return
	}
	b.cmd.Process.Kill()
	b.end("aborted")
}

// pump plays the bridge's audio into the call; hangup closes on a hangup request or bridge exit.
func (b *bridge) pump(out *stream, hangup chan struct{}) {
	var once sync.Once
	stop := func() { once.Do(func() { close(hangup) }) }
	defer stop()
	for f := range b.msgs {
		if f.kind == 'A' {
			out.push(f.data)
			continue
		}
		var e map[string]string
		if json.Unmarshal(f.data, &e) != nil {
			continue
		}
		switch e["event"] {
		case "flush":
			out.flush()
		case "hangup":
			stop()
		}
	}
}

// stream is a live AudioSource: whole frames from Gemini, silence while none are queued.
type stream struct {
	mu  sync.Mutex
	buf []float32
}

func (s *stream) push(pcm []byte) {
	samples := make([]float32, len(pcm)/2)
	for i := range samples {
		samples[i] = float32(int16(binary.LittleEndian.Uint16(pcm[2*i:]))) / 32768
	}
	s.mu.Lock()
	s.buf = append(s.buf, samples...)
	s.mu.Unlock()
}

func (s *stream) ReadFrame() ([]float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.buf) < mc.FrameSamples {
		return nil, nil
	}
	frame := append([]float32(nil), s.buf[:mc.FrameSamples]...)
	s.buf = s.buf[mc.FrameSamples:]
	return frame, nil
}

func (s *stream) Close() error { return nil }

func (s *stream) flush() {
	s.mu.Lock()
	s.buf = nil
	s.mu.Unlock()
}

func (s *stream) waitDrained(timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		s.mu.Lock()
		empty := len(s.buf) < mc.FrameSamples
		s.mu.Unlock()
		if empty {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
}
