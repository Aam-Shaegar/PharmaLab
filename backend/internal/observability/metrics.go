package observability

import (
	"fmt"
	"io"
	"sync/atomic"
	"time"
)

type Timer struct{ count, nanoseconds atomic.Uint64 }

func (t *Timer) Observe(start time.Time) {
	t.count.Add(1)
	t.nanoseconds.Add(uint64(time.Since(start)))
}
func (t *Timer) write(w io.Writer, name, duration string) {
	fmt.Fprintf(w, "# TYPE %s_requests_total counter\n%s_requests_total %d\n# TYPE %s_duration_seconds summary\n%s_duration_seconds_count %d\n%s_duration_seconds_sum %g\n", name, name, t.count.Load(), duration, duration, t.count.Load(), duration, float64(t.nanoseconds.Load())/1e9)
}

var HTTP, GRPC Timer

func Write(w io.Writer) {
	HTTP.write(w, "http", "http_request")
	GRPC.write(w, "grpc_client", "grpc_client")
}
