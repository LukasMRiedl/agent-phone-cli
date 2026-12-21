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
	if frame, _ := s.ReadFrame(); len(frame) != 0 {
		t.Fatal("flush kept audio")
	}
}

func TestEncodeFrame(t *testing.T) {
	got := encode('E', []byte("{}"))
	if got[0] != 'E' || binary.BigEndian.Uint32(got[1:5]) != 2 || string(got[5:]) != "{}" {
		t.Fatalf("bad frame %v", got)
	}
}
