package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadConfig(t *testing.T) {
	home := t.TempDir()
	write := func(text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(home, "config.json"), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := loadConfig(home); err == nil {
		t.Fatal("missing file accepted")
	}
	for _, bad := range []string{`{`, `{}`, `{"phone": "015551234567"}`, `{"phone": "+1 555 123 4567"}`} {
		write(bad)
		if _, err := loadConfig(home); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
	write(`{"phone": "+15551234567", "notify_command": "cat", "language": "en-US"}`)
	if c, err := loadConfig(home); err != nil || c.Phone != "+15551234567" || c.NotifyCommand != "cat" {
		t.Fatalf("got %+v, %v", c, err)
	}
}

func TestExampleConfigsAreValid(t *testing.T) {
	examples, _ := filepath.Glob("examples/*/config.json")
	for _, path := range append(examples, "config.example.json") {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		home := t.TempDir()
		if err := os.WriteFile(filepath.Join(home, "config.json"), data, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := loadConfig(home); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
}
