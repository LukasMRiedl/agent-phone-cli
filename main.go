// whatsapp-gemini-live keeps a WhatsApp link open and holds phone calls with Gemini Live.
//
//	whatsapp-gemini-live pair                  link the assistant's WhatsApp account (QR code)
//	whatsapp-gemini-live serve                 run the service
//	whatsapp-gemini-live call --reason "…"     ask the service to call you; returns at once
//	whatsapp-gemini-live status                connection and call state
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	wa "github.com/polymorfa/hypermeow"
	"github.com/polymorfa/hypermeow/proto/waCompanionReg"
	"github.com/polymorfa/hypermeow/store"
	"github.com/polymorfa/hypermeow/store/sqlstore"
	"github.com/polymorfa/hypermeow/types"
	"github.com/polymorfa/hypermeow/types/events"
	mc "github.com/purpshell/meowcaller"
	"github.com/skip2/go-qrcode"
	"google.golang.org/protobuf/proto"
	_ "modernc.org/sqlite"
)

const homeEnv = "WHATSAPP_GEMINI_LIVE_HOME"

const (
	bridgeReadyOut = 60 * time.Second // context command and Gemini setup before dialing
	bridgeReadyIn  = 10 * time.Second // the phone is ringing meanwhile
	answerTimeout  = 45 * time.Second
	callLimit      = 17 * time.Minute // the bridge winds down at 14 and hangs up at 15:30
)

// config holds the fields of config.json the service needs; bridge.py reads and checks all of them.
type config struct {
	Phone         string `json:"phone"`
	NotifyCommand string `json:"notify_command"`
}

var phonePattern = regexp.MustCompile(`^\+[1-9][0-9]{6,14}$`)

func loadConfig(home string) (config, error) {
	var c config
	data, err := os.ReadFile(filepath.Join(home, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(data, &c); err != nil {
		return c, fmt.Errorf("config.json: %w", err)
	}
	if !phonePattern.MatchString(c.Phone) {
		return c, errors.New(`config.json: "phone" must be your number in international format, e.g. "+15551234567"`)
	}
	return c, nil
}

// stateHome returns the private directory with configuration and state.
func stateHome() (string, error) {
	if dir := os.Getenv(homeEnv); dir != "" {
		return filepath.Abs(dir)
	}
	user, err := os.UserHomeDir()
	return filepath.Join(user, ".whatsapp-gemini-live"), err
}

func main() {
	syscall.Umask(0o077)
	home, err := stateHome()
	if err == nil {
		os.Setenv(homeEnv, home) // for bridge.py
		err = os.MkdirAll(home, 0o700)
	}
	if err == nil {
		err = run(home, os.Args[1:])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(home string, args []string) error {
	switch {
	case len(args) == 1 && args[0] == "pair":
		return pair(home)
	case len(args) == 1 && args[0] == "serve":
		return serve(home)
	case len(args) == 1 && args[0] == "status":
		return request(home, map[string]string{"cmd": "status"})
	case len(args) == 3 && args[0] == "call" && args[1] == "--reason" && strings.TrimSpace(args[2]) != "":
		return request(home, map[string]string{"cmd": "call", "reason": strings.TrimSpace(args[2])})
	}
	return errors.New(`usage: whatsapp-gemini-live pair | serve | status | call --reason "why you are calling"`)
}

func request(home string, req map[string]string) error {
	conn, err := net.DialTimeout("unix", filepath.Join(home, "voice.sock"), 3*time.Second)
	if err != nil {
		return fmt.Errorf("the service is not running: %w", err)
	}
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(10 * time.Second))
	if err := json.NewEncoder(conn).Encode(req); err != nil {
		return err
	}
	var resp map[string]any
	if err := json.NewDecoder(conn).Decode(&resp); err != nil {
		return err
	}
	out, _ := json.MarshalIndent(resp, "", "  ")
	fmt.Println(string(out))
	if resp["ok"] != true {
		os.Exit(2)
	}
	return nil
}

// lockDevice keeps a second process off the same WhatsApp device.
func lockDevice(home string) (*os.File, error) {
	lock, err := os.OpenFile(filepath.Join(home, "device.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		lock.Close()
		return nil, errors.New("another whatsapp-gemini-live process is using this WhatsApp device; stop it first")
	}
	return lock, nil
}

func openDevice(ctx context.Context, home string) (*sqlstore.Container, *store.Device, error) {
	db, err := sqlstore.New(ctx, "sqlite", "file:"+filepath.Join(home, "whatsapp.db")+"?_pragma=foreign_keys(1)&_pragma=busy_timeout(5000)", nil)
	if err != nil {
		return nil, nil, fmt.Errorf("store unavailable: %w", err)
	}
	dev, err := db.GetFirstDevice(ctx)
	if err != nil {
		db.Close()
		return nil, nil, err
	}
	return db, dev, nil
}

// useLatestVersion announces the current WhatsApp Web version and reports whether that is a change.
func useLatestVersion(ctx context.Context) bool {
	version, err := wa.GetLatestVersion(ctx, nil)
	if err != nil {
		fmt.Fprintln(os.Stderr, "WhatsApp version check failed:", err)
		return false
	}
	changed := *version != store.GetWAVersion()
	store.SetWAVersion(*version)
	return changed
}

// ---------- pairing ----------

func pair(home string) error {
	lock, err := lockDevice(home)
	if err != nil {
		return err
	}
	defer lock.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	// Shown under "Linked devices"; read at pairing time.
	store.DeviceProps.Os = proto.String("whatsapp-gemini-live")
	store.DeviceProps.PlatformType = waCompanionReg.DeviceProps_CHROME.Enum()
	db, dev, err := openDevice(ctx, home)
	if err != nil {
		return err
	}
	defer db.Close()
	if dev.ID != nil {
		return fmt.Errorf("already linked to +%s; to link another account, remove this device in WhatsApp and delete %s",
			dev.ID.User, filepath.Join(home, "whatsapp.db"))
	}
	useLatestVersion(ctx)
	client := wa.NewClient(dev, nil)
	defer client.Disconnect()
	// After pairing, WhatsApp drops the connection once and the client logs in with the new
	// credentials. Only that second connection is authenticated and raises Connected.
	connected := make(chan struct{}, 1)
	client.AddEventHandler(func(evt any) {
		if _, ok := evt.(*events.Connected); ok {
			select {
			case connected <- struct{}{}:
			default:
			}
		}
	})
	codes, err := client.GetQRChannel(ctx)
	if err != nil {
		return err
	}
	if err := client.Connect(); err != nil {
		return fmt.Errorf("connect: %w", err)
	}
	fmt.Println("Open WhatsApp on the phone of the ASSISTANT's account > Linked devices > Link a device, and scan:")
	paired := false
	for item := range codes {
		switch item.Event {
		case "code":
			qr, err := qrcode.New(item.Code, qrcode.Low)
			if err != nil {
				return err
			}
			fmt.Println(qr.ToSmallString(false))
		case "success":
			paired = true
		default:
			return fmt.Errorf("pairing failed: %s", item.Event)
		}
	}
	if !paired {
		return errors.New("pairing timed out")
	}
	select {
	case <-connected:
	case <-ctx.Done():
		return errors.New("paired, but WhatsApp did not come back online in time; try `status` after starting the service")
	}
	// A device without a push name cannot announce itself, and calls are only signalled to
	// devices that did.
	if client.Store.PushName == "" {
		client.Store.PushName = "Assistant"
	}
	if err := client.SendPresence(ctx, types.PresenceAvailable); err != nil {
		fmt.Fprintln(os.Stderr, "send presence failed:", err)
	}
	if err := client.Store.Save(ctx); err != nil {
		return err
	}
	time.Sleep(5 * time.Second) // let the first key and contact sync finish
	fmt.Printf("Linked to +%s.\n", client.Store.ID.User)
	return nil
}

// ---------- service ----------

type service struct {
	cfg   config
	wa    *wa.Client
	calls *mc.Client

	mu       sync.Mutex
	owner    []types.JID // WhatsApp's ids for cfg.Phone, once looked up
	busy     bool
	problem  string // blocks calls until WhatsApp is linked and connected again
	warned   string
	conn     string
	lastCall string
}

func serve(home string) error {
	cfg, err := loadConfig(home)
	if err != nil {
		return err
	}
	if os.Getenv("GEMINI_API_KEY") == "" {
		return errors.New("GEMINI_API_KEY is not set")
	}
	if err := checkBridge(); err != nil {
		return err
	}
	lock, err := lockDevice(home)
	if err != nil {
		return err
	}
	defer lock.Close()

	ctx := context.Background()
	db, dev, err := openDevice(ctx, home)
	if err != nil {
		return err
	}
	defer db.Close()
	if dev.ID == nil {
		return errors.New("WhatsApp is not linked yet; run `whatsapp-gemini-live pair` first")
	}

	sock := filepath.Join(home, "voice.sock")
	os.Remove(sock) // left over after a crash; device.lock rules out a running service
	ln, err := net.Listen("unix", sock)
	if err != nil {
		return err
	}
	defer ln.Close()

	useLatestVersion(ctx)
	s := &service{cfg: cfg, conn: "connecting"}
	s.wa = wa.NewClient(dev, nil)
	s.calls = mc.NewClient(s.wa)
	if err := s.calls.HookError(); err != nil {
		return fmt.Errorf("meowcaller does not work with this version of hypermeow: %w", err)
	}
	s.wa.AddEventHandler(s.onEvent)
	s.calls.OnIncomingCall(s.onIncoming)
	go s.connect()
	defer s.wa.Disconnect()

	for {
		conn, err := ln.Accept()
		if err != nil {
			return err
		}
		go s.handle(conn)
	}
}

func (s *service) connect() {
	for err := s.wa.Connect(); err != nil; err = s.wa.Connect() {
		fmt.Fprintln(os.Stderr, "WhatsApp connect failed, retrying:", err)
		time.Sleep(time.Minute)
	}
}

func (s *service) handle(conn net.Conn) {
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(10 * time.Second))
	var req map[string]string
	if err := json.NewDecoder(conn).Decode(&req); err != nil {
		return
	}
	var resp map[string]any
	switch req["cmd"] {
	case "status":
		resp = s.status()
	case "call":
		resp = s.startCall(req["reason"])
	default:
		resp = map[string]any{"ok": false, "error": "unknown command"}
	}
	json.NewEncoder(conn).Encode(resp)
}

func (s *service) status() map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	return map[string]any{"ok": s.problem == "", "whatsapp": s.conn, "problem": s.problem,
		"call_active": s.busy, "last_call": s.lastCall}
}

func (s *service) ready() error {
	if s.problem != "" {
		return errors.New(s.problem)
	}
	if !s.wa.IsConnected() || !s.wa.IsLoggedIn() {
		return errors.New("WhatsApp is not connected right now")
	}
	if s.busy {
		return errors.New("a call is already running")
	}
	return nil
}

func (s *service) startCall(reason string) map[string]any {
	if strings.TrimSpace(reason) == "" {
		return map[string]any{"ok": false, "error": "reason is missing"}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return map[string]any{"ok": false, "error": err.Error()}
	}
	s.busy = true
	go s.outgoing(reason)
	return map[string]any{"ok": true, "info": "The call is being prepared."}
}

func (s *service) done(result string) {
	s.mu.Lock()
	s.busy = false
	s.lastCall = time.Now().Format("2006-01-02 15:04") + " " + result
	s.mu.Unlock()
	fmt.Fprintln(os.Stderr, "call finished:", result)
}

// ---------- WhatsApp state and warnings ----------

func (s *service) onEvent(evt any) {
	switch e := evt.(type) {
	case *events.Connected:
		s.setConn("connected")
		go s.findOwner()
	case *events.Disconnected:
		s.setConn("disconnected, reconnecting")
	case *events.LoggedOut:
		s.fail(fmt.Sprintf("WhatsApp logged this device out (%v). Calls need a new pairing.", e.Reason))
	case *events.ClientOutdated:
		go s.renewVersion()
	case *events.TemporaryBan:
		s.fail(fmt.Sprintf("WhatsApp temporarily banned the account: %v", e))
	case *events.StreamReplaced:
		s.fail("Another session took over the WhatsApp connection. Restart the service.")
	}
}

// renewVersion handles a connection refused as outdated, which happens to a service that has been
// running for long: reconnect with the current version, or give up if that is what was refused.
func (s *service) renewVersion() {
	if !useLatestVersion(context.Background()) {
		s.fail("WhatsApp reports an outdated client. Calls need an update of meowcaller and hypermeow.")
		return
	}
	s.wa.Disconnect()
	s.connect()
}

// findOwner looks up WhatsApp's own ids for the configured number: callers appear under a hidden id
// (LID), and in some countries the number itself is written differently.
func (s *service) findOwner() {
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	found, err := s.wa.IsOnWhatsApp(ctx, []string{s.cfg.Phone})
	if err != nil {
		fmt.Fprintln(os.Stderr, "looking up the configured number failed:", err)
		return
	}
	var owner []types.JID
	for _, account := range found {
		if !account.IsIn {
			continue
		}
		for _, id := range []types.JID{account.JID, account.PhoneNumber} {
			if !id.IsEmpty() {
				owner = append(owner, id.ToNonAD())
			}
		}
	}
	if owner == nil {
		fmt.Fprintln(os.Stderr, "the configured number is not on WhatsApp")
		return
	}
	s.mu.Lock()
	s.owner = owner
	s.mu.Unlock()
}

func (s *service) setConn(state string) {
	s.mu.Lock()
	s.conn = state
	s.mu.Unlock()
}

// fail blocks calls and notifies once per distinct problem.
func (s *service) fail(problem string) {
	s.mu.Lock()
	s.problem, s.conn = problem, "failed"
	repeat := s.warned == problem
	s.warned = problem
	s.mu.Unlock()
	fmt.Fprintln(os.Stderr, "problem:", problem)
	if !repeat {
		go s.notify("Phone: " + problem)
	}
}

// notify hands a message to notify_command on stdin.
func (s *service) notify(text string) {
	if s.cfg.NotifyCommand == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "sh", "-c", s.cfg.NotifyCommand)
	cmd.Stdin = strings.NewReader(text)
	if out, err := cmd.CombinedOutput(); err != nil {
		fmt.Fprintf(os.Stderr, "notify_command failed: %v %s\n", err, out)
	}
}

// ---------- calls ----------

// isOwner reports whether the peer is the configured number: by the ids findOwner has looked up, or
// by the phone number the store knows for a hidden id (LID).
func (s *service) isOwner(peer types.JID) bool {
	s.mu.Lock()
	known := slices.Contains(s.owner, peer.ToNonAD())
	s.mu.Unlock()
	if known {
		return true
	}
	if peer.Server == types.HiddenUserServer {
		pn, err := s.wa.Store.LIDs.GetPNForLID(context.Background(), peer)
		if err != nil || pn.IsEmpty() {
			return false
		}
		peer = pn
	}
	return peer.Server == types.DefaultUserServer && "+"+peer.User == s.cfg.Phone
}

// refusal says why an incoming call must not be answered, or nothing if it may be.
func (s *service) refusal(peer types.JID, group bool) string {
	switch {
	case group:
		return "a group call: others could talk to the assistant"
	case !s.isOwner(peer):
		return "a call from another number"
	}
	return ""
}

func (s *service) onIncoming(call *mc.Call) {
	_, group := call.GroupState()
	if why := s.refusal(call.Peer(), group); why != "" {
		call.Reject()
		fmt.Fprintln(os.Stderr, "rejected", why)
		return
	}
	s.mu.Lock()
	if s.busy {
		s.mu.Unlock()
		call.Reject()
		return
	}
	s.busy = true
	s.mu.Unlock()
	go func() {
		b, err := startBridge("in", "")
		if err == nil {
			err = b.waitReady(bridgeReadyIn)
		}
		if err != nil {
			b.stop()
			call.Reject()
			go s.notify(fmt.Sprintf("Phone: I had to reject your call, my voice was not ready (%v).", err))
			s.done(fmt.Sprintf("rejected, Gemini not ready (%v)", err))
			return
		}
		s.done(s.converse(call, b, true))
	}()
}

func (s *service) outgoing(reason string) {
	b, err := startBridge("out", reason)
	if err == nil {
		err = b.waitReady(bridgeReadyOut)
	}
	if err != nil {
		b.stop()
		go s.notify(fmt.Sprintf("Phone: I wanted to call you, but my voice was not ready (%v). Reason for the call: %s", err, reason))
		s.done(fmt.Sprintf("not dialed, Gemini not ready (%v)", err))
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), answerTimeout+callLimit)
	defer cancel()
	call, err := s.calls.Call(ctx, s.cfg.Phone)
	if err != nil {
		b.end("dial failed: " + err.Error())
		s.done("dial failed: " + err.Error())
		return
	}
	s.done(s.converse(call, b, false))
}

var errBridgeExited = errors.New("the connection to Gemini broke off")

// ringingCall is what pickup needs of a meowcaller call.
type ringingCall interface {
	OnReady(func())
	OnEnd(func(string))
	Answer() error
	Hangup() error
}

// pickup registers the end callback and waits until media flows (answering an incoming call first).
func pickup(call ringingCall, answer bool, bridgeExited <-chan struct{}) (<-chan string, error) {
	ready := make(chan struct{}, 1)
	ended := make(chan string, 1)
	call.OnReady(func() {
		select {
		case ready <- struct{}{}:
		default:
		}
	})
	call.OnEnd(func(reason string) {
		select {
		case ended <- reason:
		default:
		}
	})
	if answer {
		if err := call.Answer(); err != nil {
			return nil, fmt.Errorf("answering failed: %w", err)
		}
	}
	timer := time.NewTimer(answerTimeout)
	defer timer.Stop()
	select {
	case <-ready:
		return ended, nil
	case reason := <-ended:
		return nil, fmt.Errorf("not answered (%s)", reason)
	case <-bridgeExited:
		call.Hangup()
		return nil, errBridgeExited
	case <-timer.C:
		call.Hangup()
		return nil, errors.New("not answered")
	}
}

// converse connects the call with the Gemini bridge until either side ends it.
func (s *service) converse(call *mc.Call, b *bridge, answer bool) string {
	group := make(chan struct{}, 1)
	call.OnGroupState(func(mc.GroupCallState) {
		select {
		case group <- struct{}{}:
		default:
		}
	})
	ended, err := pickup(call, answer, b.exited)
	if err != nil {
		b.end(err.Error())
		if errors.Is(err, errBridgeExited) { // it can no longer write a note itself
			go s.notify("Phone: The call did not work, " + err.Error() + " before it was answered.")
		}
		return err.Error()
	}
	out := &stream{}
	player := mc.NewPlayer()
	call.Subscribe(player)
	player.Play(out)
	b.event(map[string]string{"event": "answered"})
	call.Receive(mc.SinkFunc(b.audio))

	hangup := make(chan struct{})
	go b.pump(out, hangup)
	limit := time.NewTimer(callLimit)
	defer limit.Stop()
	var reason string
	select {
	case r := <-ended:
		reason = "hung up (" + r + ")"
	case <-hangup:
		out.waitDrained(8 * time.Second)
		time.Sleep(300 * time.Millisecond)
		call.Hangup()
		reason = "ended by the assistant"
	case <-group:
		call.Hangup()
		reason = "turned into a group call"
	case <-limit.C:
		call.Hangup()
		reason = "time limit"
	}
	call.Receive(nil)
	player.Stop()
	b.end(reason)
	return reason
}
