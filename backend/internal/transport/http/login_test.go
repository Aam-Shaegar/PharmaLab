package transport

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestCookieAndTrustedGateway(t *testing.T) {
	req := httptest.NewRequest("GET", "/healthz", nil)
	req.RemoteAddr = "127.0.0.1:8123"
	req.Header.Set("X-Forwarded-For", "192.0.2.99, 198.51.100.15")
	if clientIP(req, false) != "127.0.0.1" || clientIP(req, true) != "198.51.100.15" {
		t.Fatal("incorrect gateway boundary")
	}
	api := API{}
	api.C.Env = "production"
	w := httptest.NewRecorder()
	api.cookie(w, "opaque-value", 60)
	c := w.Result().Cookies()[0]
	if !c.Secure || !c.HttpOnly || c.SameSite != http.SameSiteLaxMode {
		t.Fatal("insecure production session")
	}
}
func TestConcurrentPasswordChecksWaitForCapacity(t *testing.T) {
	var active, peak atomic.Int32
	entered := make(chan struct{}, 8)
	release := make(chan struct{})
	h := limitPasswordWork(func(_ http.ResponseWriter, _ *http.Request) error {
		n := active.Add(1)
		for previous := peak.Load(); n > previous && !peak.CompareAndSwap(previous, n); previous = peak.Load() {
		}
		entered <- struct{}{}
		<-release
		active.Add(-1)
		return nil
	})
	var group sync.WaitGroup
	for range 8 {
		group.Add(1)
		go func() {
			defer group.Done()
			if e := h(httptest.NewRecorder(), httptest.NewRequest("POST", "/auth/login", nil)); e != nil {
				t.Error(e)
			}
		}()
	}
	for range 2 {
		select {
		case <-entered:
		case <-time.After(2 * time.Second):
			close(release)
			group.Wait()
			t.Fatal("admitted logins did not start")
		}
	}
	close(release)
	group.Wait()
	if peak.Load() != 2 {
		t.Fatalf("parallel password hashes: %d", peak.Load())
	}
}
