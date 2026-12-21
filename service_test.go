package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/polymorfa/hypermeow/types"
)

func TestOnlyTheConfiguredNumberIsOwner(t *testing.T) {
	s := &service{cfg: config{Phone: "+15551234567"}}
	if !s.isOwner(types.NewJID("15551234567", types.DefaultUserServer)) {
		t.Error("own number refused")
	}
	for _, peer := range []types.JID{
		types.NewJID("15551234568", types.DefaultUserServer),
		types.NewJID("15551234567", types.GroupServer),
		{},
	} {
		if s.isOwner(peer) {
			t.Errorf("accepted %v", peer)
		}
	}
}

// WhatsApp's own form of a number can differ from the dialed one, and callers may only be known by LID.
func TestOwnerIsRecognizedByResolvedIDs(t *testing.T) {
	lid := types.NewJID("987654321", types.HiddenUserServer)
	pn := types.NewJID("551187654321", types.DefaultUserServer)
	s := &service{cfg: config{Phone: "+5511987654321"}, owner: []types.JID{lid, pn}}
	device := lid
	device.Device = 7
	for _, peer := range []types.JID{lid, pn, device} {
		if !s.isOwner(peer) {
			t.Errorf("refused %v", peer)
		}
	}
	if s.isOwner(types.NewJID("551187654322", types.DefaultUserServer)) {
		t.Error("accepted another number")
	}
}

func TestGroupCallsAreRefused(t *testing.T) {
	s := &service{cfg: config{Phone: "+15551234567"}}
	owner := types.NewJID("15551234567", types.DefaultUserServer)
	if why := s.refusal(owner, false); why != "" {
		t.Errorf("refused the owner: %s", why)
	}
	if s.refusal(owner, true) == "" {
		t.Error("accepted a group call")
	}
	if s.refusal(types.NewJID("1", types.DefaultUserServer), false) == "" {
		t.Error("accepted another number")
	}
}

type fakeCall struct{ hungUp bool }

func (c *fakeCall) OnReady(func())     {}
func (c *fakeCall) OnEnd(func(string)) {}
func (c *fakeCall) Answer() error      { return nil }
func (c *fakeCall) Hangup() error      { c.hungUp = true; return nil }

func TestPickupStopsRingingWhenTheBridgeExits(t *testing.T) {
	call, exited := &fakeCall{}, make(chan struct{})
	close(exited)
	start := time.Now()
	if _, err := pickup(call, false, exited); !errors.Is(err, errBridgeExited) {
		t.Fatalf("got %v", err)
	}
	if !call.hungUp || time.Since(start) > time.Second {
		t.Fatalf("hung up: %v after %v", call.hungUp, time.Since(start))
	}
}

func TestNotifyPassesTextOnStdin(t *testing.T) {
	out := filepath.Join(t.TempDir(), "out")
	s := &service{cfg: config{NotifyCommand: "cat > '" + out + "'"}}
	s.notify("Phone: $(id) `id`")
	if got, err := os.ReadFile(out); err != nil || string(got) != "Phone: $(id) `id`" {
		t.Fatalf("got %q, %v", got, err)
	}
}
