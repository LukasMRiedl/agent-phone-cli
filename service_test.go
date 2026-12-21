package main

import (
	"os"
	"path/filepath"
	"testing"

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

func TestNotifyPassesTextOnStdin(t *testing.T) {
	out := filepath.Join(t.TempDir(), "out")
	s := &service{cfg: config{NotifyCommand: "cat > '" + out + "'"}}
	s.notify("Phone: $(id) `id`")
	if got, err := os.ReadFile(out); err != nil || string(got) != "Phone: $(id) `id`" {
		t.Fatalf("got %q, %v", got, err)
	}
}
