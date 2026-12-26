package main

import (
	"encoding/binary"
	"testing"

	mc "github.com/purpshell/meowcaller"
)

func TestStreamPlaysWholeFramesThenSilence(t *testing.T) {
	pcm := make([]byte, 2*mc.FrameSamples*2)
	binary.LittleEndian.PutUint16(pcm, uint16(int16(16384)))
	s := &stream{}
	s.push(pcm)
	for i := 0; i < 2; i++ {
		frame, err := s.ReadFrame()
		if err != nil || len(frame) != mc.FrameSamples {
			t.Fatalf("frame %d: len %d err %v", i, len(frame), err)
		}
		if i == 0 && frame[0] != 0.5 {
			t.Fatalf("sample %v, want 0.5", frame[0])
		}
	}
	if frame, err := s.ReadFrame(); err != nil || len(frame) != 0 {
		t.Fatalf("want silence, got len %d err %v", len(frame), err)
	}
	s.push(pcm)
	s.flush()
	if frame, _ := s.ReadFrame(); len(frame) != mc.FrameSamples || frame[len(frame)-1] != 0 {
		t.Fatal("flush does not fade out")
	}
	if frame, _ := s.ReadFrame(); len(frame) != 0 {
		t.Fatal("flush kept audio")
	}
}

func TestVolumeMovesWithoutJumps(t *testing.T) {
	pcm := make([]byte, 2*mc.FrameSamples*4)
	for i := 0; i < len(pcm); i += 2 {
		binary.LittleEndian.PutUint16(pcm[i:], uint16(int16(16384)))
	}
	s := &stream{}
	last := float32(0.5)
	play := func(frames int, end float32) {
		for i := 0; i < frames; i++ {
			frame, _ := s.ReadFrame()
			for _, v := range frame {
				if d := v - last; d > 0.001 || d < -0.001 {
					t.Fatalf("jump from %v to %v", last, v)
				}
				last = v
			}
		}
		if d := last - end; d > 0.001 || d < -0.001 {
			t.Fatalf("volume ends at %v, want %v", last, end)
		}
	}
	s.push(pcm)
	s.setGain(0.3)
	play(2, 0.15)
	s.setGain(1)
	play(2, 0.5)
	s.setGain(0.3)
	s.push(pcm)
	play(2, 0.15)
	s.flush()
	play(1, 0)
	s.push(pcm)
	if frame, _ := s.ReadFrame(); frame[0] != 0.5 {
		t.Fatalf("after a flush the volume is %v, want full", frame[0]*2)
	}
}

func TestEncodeFrame(t *testing.T) {
	got := encode('E', []byte("{}"))
	if got[0] != 'E' || binary.BigEndian.Uint32(got[1:5]) != 2 || string(got[5:]) != "{}" {
		t.Fatalf("bad frame %v", got)
	}
}
