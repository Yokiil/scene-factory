package mjclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	// DefaultModelCacheSize is the per-worker compiled `MjModel` LRU cache capacity.
	DefaultModelCacheSize = 64
	// DefaultMaxFrameBytes (64 MiB) comfortably accommodates large inline multi-part mesh XMLs
	// and multi-variant randomization responses on a single NDJSON line.
	DefaultMaxFrameBytes = 64 * 1024 * 1024
)

var (
	// ErrPoolClosed indicates that an operation was attempted after Pool.Close().
	ErrPoolClosed = errors.New("mjclient: worker pool is closed")
)

// ServerError represents an `{"ok": false, "error": "..."}` response returned by `mjbin serve`.
type ServerError struct {
	Op      string
	Message string
}

func (e *ServerError) Error() string {
	if e.Op != "" {
		return fmt.Sprintf("mjbin %s error: %s", e.Op, e.Message)
	}
	return fmt.Sprintf("mjbin error: %s", e.Message)
}

// PoolConfig customizes a persistent `mjbin serve` worker pool.
type PoolConfig struct {
	BinaryPath     string
	Workers        int
	ModelCacheSize int
	MaxFrameBytes  int
}

// Pool manages a fixed-capacity pool of persistent `mjbin serve` subprocesses
// communicating over newline-delimited JSON (NDJSON) pipes.
//
// Concurrency & Fault-Tolerance Guarantees:
//   - Lock-free channel checkout (`chan *worker`) lets thousands of goroutines share N workers.
//   - If a call's `context.Context` times out or is canceled mid-flight, or if a worker process
//     crashes or produces a framing error, that worker subprocess is immediately killed and
//     replaced transparently on the next checkout so stale stdout lines can NEVER desynchronize
//     subsequent requests.
type Pool struct {
	binPath        string
	workersCount   int
	modelCacheSize int
	maxFrameBytes  int

	slots   chan *worker
	reqSeq  atomic.Uint64
	closed  atomic.Bool
	closeMu sync.Mutex
}

type worker struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	reader *bufio.Reader
	stderr *cappedBuffer
	alive  bool
}

type cappedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
	max int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.buf.Len() < c.max {
		rem := c.max - c.buf.Len()
		if len(p) > rem {
			c.buf.Write(p[:rem])
		} else {
			c.buf.Write(p)
		}
	}
	return len(p), nil
}

func (c *cappedBuffer) String() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return strings.TrimSpace(c.buf.String())
}

// NewPool locates `mjbin`, pre-warms `workers` persistent `mjbin serve` subprocesses,
// and verifies readiness. If `workers <= 0`, `runtime.NumCPU()` is used.
func NewPool(binPath string, workers int) (*Pool, error) {
	return NewPoolWithConfig(PoolConfig{
		BinaryPath:     binPath,
		Workers:        workers,
		ModelCacheSize: DefaultModelCacheSize,
		MaxFrameBytes:  DefaultMaxFrameBytes,
	})
}

// NewPoolWithConfig creates a worker pool with explicit cache and frame-size settings.
func NewPoolWithConfig(cfg PoolConfig) (*Pool, error) {
	resolved, err := FindBinary(cfg.BinaryPath)
	if err != nil {
		return nil, err
	}
	n := cfg.Workers
	if n <= 0 {
		n = runtime.NumCPU()
		if n < 1 {
			n = 1
		}
	}
	cacheSize := cfg.ModelCacheSize
	if cacheSize <= 0 {
		cacheSize = DefaultModelCacheSize
	}
	maxFrame := cfg.MaxFrameBytes
	if maxFrame < 4*1024*1024 {
		maxFrame = DefaultMaxFrameBytes
	}

	p := &Pool{
		binPath:        resolved,
		workersCount:   n,
		modelCacheSize: cacheSize,
		maxFrameBytes:  maxFrame,
		slots:          make(chan *worker, n),
	}

	started := make([]*worker, 0, n)
	for i := 0; i < n; i++ {
		w, sErr := p.spawnWorker()
		if sErr != nil {
			for _, prev := range started {
				prev.kill()
			}
			return nil, sErr
		}
		started = append(started, w)
	}
	for _, w := range started {
		p.slots <- w
	}
	return p, nil
}

// BinaryPath returns the resolved absolute path to the `mjbin` executable backing this pool.
func (p *Pool) BinaryPath() string { return p.binPath }

// Size returns the configured number of concurrent `mjbin serve` worker processes.
func (p *Pool) Size() int { return p.workersCount }

func (p *Pool) spawnWorker() (*worker, error) {
	cmd := exec.Command(p.binPath, "serve", "--cache-models", strconv.Itoa(p.modelCacheSize))
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("mjclient: failed to open worker stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("mjclient: failed to open worker stdout pipe: %w", err)
	}
	stderrBuf := &cappedBuffer{max: 16 * 1024}
	cmd.Stderr = stderrBuf

	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("mjclient: failed to start %s serve: %w", p.binPath, err)
	}
	return &worker{
		cmd:    cmd,
		stdin:  stdin,
		reader: bufio.NewReaderSize(stdout, 256*1024),
		stderr: stderrBuf,
		alive:  true,
	}, nil
}

func (w *worker) kill() {
	if w == nil {
		return
	}
	w.alive = false
	if w.stdin != nil {
		_ = w.stdin.Close()
	}
	if w.cmd != nil && w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
		_, _ = w.cmd.Process.Wait()
	}
}

func (w *worker) readLine(maxBytes int) ([]byte, error) {
	var full []byte
	for {
		frag, isPrefix, err := w.reader.ReadLine()
		if len(frag) > 0 {
			if len(full)+len(frag) > maxBytes {
				return nil, fmt.Errorf("mjclient: response frame exceeded %d bytes", maxBytes)
			}
			full = append(full, frag...)
		}
		if err != nil {
			return nil, err
		}
		if !isPrefix {
			return full, nil
		}
	}
}

// Close shuts down all `mjbin serve` worker subprocesses and releases their resources.
func (p *Pool) Close() error {
	p.closeMu.Lock()
	defer p.closeMu.Unlock()
	if p.closed.Swap(true) {
		return nil
	}
	for i := 0; i < p.workersCount; i++ {
		select {
		case w := <-p.slots:
			if w != nil {
				w.kill()
			}
		default:
			// In-flight workers will notice `p.closed.Load()` upon return and self-terminate.
		}
	}
	return nil
}

// Call sends a raw NDJSON request to an available worker and unmarshals `result` into `out`.
func (p *Pool) Call(ctx context.Context, op string, xml string, xmlPath string, params any, out any) (CallMetadata, error) {
	var meta CallMetadata
	if p.closed.Load() {
		return meta, ErrPoolClosed
	}

	var w *worker
	select {
	case <-ctx.Done():
		return meta, ctx.Err()
	case w = <-p.slots:
	}

	if p.closed.Load() {
		if w != nil {
			w.kill()
		}
		return meta, ErrPoolClosed
	}

	// Respawn lazily if the previous user put a dead placeholder slot back after crash/timeout.
	if w == nil || !w.alive {
		fresh, err := p.spawnWorker()
		if err != nil {
			// Return nil slot so pool capacity never deadlocks!
			p.returnSlot(nil)
			return meta, err
		}
		w = fresh
	}

	reqID := "req_" + strconv.FormatUint(p.reqSeq.Add(1), 10)
	env := RequestEnvelope{
		ID:      reqID,
		Op:      op,
		XML:     xml,
		XMLPath: xmlPath,
		Params:  params,
	}
	payload, err := json.Marshal(env)
	if err != nil {
		p.returnSlot(w)
		return meta, fmt.Errorf("mjclient: marshal request: %w", err)
	}
	payload = append(payload, '\n')

	type ioResult struct {
		line []byte
		err  error
	}
	doneCh := make(chan ioResult, 1)
	go func(wk *worker, reqBytes []byte, limit int) {
		if _, wErr := wk.stdin.Write(reqBytes); wErr != nil {
			doneCh <- ioResult{err: wErr}
			return
		}
		for {
			line, rErr := wk.readLine(limit)
			if rErr != nil {
				doneCh <- ioResult{err: rErr}
				return
			}
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) == 0 {
				continue
			}
			doneCh <- ioResult{line: trimmed}
			return
		}
	}(w, payload, p.maxFrameBytes)

	select {
	case <-ctx.Done():
		// Kill the worker immediately to unblock its pending ReadLine/Write and prevent
		// a delayed response from corrupting the next caller's stream.
		w.kill()
		<-doneCh
		p.returnSlot(nil)
		return meta, ctx.Err()

	case res := <-doneCh:
		if res.err != nil {
			errMsg := w.stderr.String()
			w.kill()
			// Automatic transparent single retry if the worker died unexpectedly before answering
			// and the caller's context is still active.
			if ctx.Err() == nil && !p.closed.Load() {
				if fresh, sErr := p.spawnWorker(); sErr == nil {
					if retryLine, retryErr := syncRoundtrip(ctx, fresh, payload, p.maxFrameBytes); retryErr == nil {
						return p.decodeAndReturn(fresh, op, reqID, retryLine, out)
					}
					fresh.kill()
				}
			}
			p.returnSlot(nil)
			if errMsg != "" {
				return meta, fmt.Errorf("mjclient: worker I/O failed (%v): %s", res.err, errMsg)
			}
			return meta, fmt.Errorf("mjclient: worker I/O failed: %w", res.err)
		}
		return p.decodeAndReturn(w, op, reqID, res.line, out)
	}
}

func syncRoundtrip(ctx context.Context, w *worker, payload []byte, maxBytes int) ([]byte, error) {
	type ioResult struct {
		line []byte
		err  error
	}
	ch := make(chan ioResult, 1)
	go func() {
		if _, err := w.stdin.Write(payload); err != nil {
			ch <- ioResult{err: err}
			return
		}
		for {
			line, err := w.readLine(maxBytes)
			if err != nil {
				ch <- ioResult{err: err}
				return
			}
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) == 0 {
				continue
			}
			ch <- ioResult{line: trimmed}
			return
		}
	}()
	select {
	case <-ctx.Done():
		w.kill()
		<-ch
		return nil, ctx.Err()
	case r := <-ch:
		return r.line, r.err
	}
}

func (p *Pool) decodeAndReturn(w *worker, op string, reqID string, rawLine []byte, out any) (CallMetadata, error) {
	var resp ResponseEnvelope
	if err := json.Unmarshal(rawLine, &resp); err != nil {
		w.kill()
		p.returnSlot(nil)
		return CallMetadata{}, fmt.Errorf("mjclient: malformed NDJSON from worker: %w (raw=%q)", err, truncateBytes(rawLine, 240))
	}
	if resp.ID != "" && resp.ID != reqID {
		// Frame ID mismatch means stream desync; recycle worker defensively.
		w.kill()
		p.returnSlot(nil)
		return CallMetadata{}, fmt.Errorf("mjclient: response ID mismatch (want %q, got %q)", reqID, resp.ID)
	}

	// Stream framing is healthy -> return live worker immediately to the pool!
	p.returnSlot(w)

	meta := CallMetadata{
		ElapsedUs: resp.ElapsedUs,
		CacheHit:  resp.CacheHit,
	}
	if !resp.OK {
		return meta, &ServerError{Op: op, Message: resp.Error}
	}
	if out != nil && len(resp.Result) > 0 {
		if err := json.Unmarshal(resp.Result, out); err != nil {
			return meta, fmt.Errorf("mjclient: decode %s result: %w", op, err)
		}
	}
	return meta, nil
}

func (p *Pool) returnSlot(w *worker) {
	if p.closed.Load() {
		if w != nil {
			w.kill()
		}
		return
	}
	p.slots <- w
}

// Doctor queries a live worker's build & MuJoCo version metadata (`op = "doctor"`).
func (p *Pool) Doctor(ctx context.Context) (*DoctorReport, error) {
	var rep DoctorReport
	meta, err := p.Call(ctx, "doctor", "", "", struct{}{}, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Verify evaluates an inline MJCF XML string under Physics Review V2 (`op = "verify"`).
func (p *Pool) Verify(ctx context.Context, xml string, opts VerifyOptions) (*VerifyReport, error) {
	var rep VerifyReport
	meta, err := p.Call(ctx, "verify", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// VerifyFile evaluates an MJCF XML file on disk under Physics Review V2 (`op = "verify"`).
func (p *Pool) VerifyFile(ctx context.Context, xmlPath string, opts VerifyOptions) (*VerifyReport, error) {
	var rep VerifyReport
	meta, err := p.Call(ctx, "verify", "", xmlPath, opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Settle runs 3-stage 6-DoF Drop-and-Settle and returns baked equilibrium XML (`op = "settle"`).
func (p *Pool) Settle(ctx context.Context, xml string, opts SettleOptions) (*SettleReport, error) {
	var rep SettleReport
	meta, err := p.Call(ctx, "settle", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// LiftCheck performs an isolated vertical lift-separation check (`op = "lift_check"`).
func (p *Pool) LiftCheck(ctx context.Context, xml string, opts LiftOptions) (*LiftReport, error) {
	var rep LiftReport
	meta, err := p.Call(ctx, "lift_check", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Randomize generates collision-checked layout/physics variants via Joint + annealed Gibbs (`op = "randomize"`).
func (p *Pool) Randomize(ctx context.Context, xml string, opts RandomizeOptions) (*RandomizeReport, error) {
	var rep RandomizeReport
	meta, err := p.Call(ctx, "randomize", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Spatial computes forward-kinematics world poses, camera S-Space coordinates, and signed geom distances (`op = "spatial"`).
func (p *Pool) Spatial(ctx context.Context, xml string, camera string) (*SpatialReport, error) {
	var rep SpatialReport
	opts := SpatialOptions{Camera: camera}
	meta, err := p.Call(ctx, "spatial", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Step advances simulation by `opts.Steps` from optional `qpos`/`qvel`/`ctrl` (`op = "step"`).
func (p *Pool) Step(ctx context.Context, xml string, opts StepOptions) (*StepReport, error) {
	var rep StepReport
	meta, err := p.Call(ctx, "step", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}

// Render produces zero-OpenGL pure-CPU software-rasterized PNG views (`op = "render"`).
func (p *Pool) Render(ctx context.Context, xml string, opts RenderOptions) (*RenderReport, error) {
	var rep RenderReport
	meta, err := p.Call(ctx, "render", xml, "", opts, &rep)
	if err != nil {
		return nil, err
	}
	rep.Meta = meta
	return &rep, nil
}
