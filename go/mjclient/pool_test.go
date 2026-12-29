package mjclient

import (
	"context"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testTabletopXML = `<mujoco model="go_sdk_tabletop">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 2.0" dir="0 0 -1"/>
    <camera name="cam_front" pos="0 -0.85 0.65" xyaxes="1 0 0 0 0.60 0.80" fovy="42"/>
    <camera name="cam_overview" pos="0.55 -0.65 0.72" xyaxes="0.768 0.640 0 -0.410 0.492 0.768" fovy="40"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.86 0.86 0.88 1"/>
    <body name="table" pos="0 0 0.02">
      <geom name="table_top" type="box" size="0.45 0.35 0.02" rgba="0.55 0.38 0.24 1"/>
    </body>
    <body name="saucer" pos="-0.12 0.0 0.05">
      <freejoint/>
      <geom name="saucer_base" type="box" size="0.08 0.08 0.01" mass="0.18" friction="0.8 0.01 0.005" rgba="0.92 0.93 0.95 1"/>
    </body>
    <body name="mug" pos="-0.12 0.0 0.105">
      <freejoint/>
      <geom name="mug_body" type="box" size="0.038 0.038 0.045" mass="0.22" friction="0.8 0.01 0.005" rgba="0.20 0.48 0.78 1"/>
    </body>
    <body name="apple" pos="0.14 0.03 0.078">
      <freejoint/>
      <geom name="apple_geom" type="sphere" size="0.038" condim="6" friction="0.7 0.012 0.008" mass="0.14" rgba="0.82 0.18 0.16 1"/>
    </body>
  </worldbody>
</mujoco>`

const testStaticCheatXML = `<mujoco model="static_cheat">
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.05"/>
    <body name="frozen_mug" pos="0 0 0.05">
      <geom type="cylinder" size="0.04 0.05"/>
    </body>
  </worldbody>
</mujoco>`

func requireBinary(tb testing.TB) string {
	tb.Helper()
	bin, err := FindBinary("")
	if err != nil {
		tb.Skipf("skipping mjclient integration test (%v)", err)
	}
	return bin
}

func TestDoctorAndOneShotCLI(t *testing.T) {
	bin := requireBinary(t)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	doc, err := DoctorCLI(ctx, bin)
	if err != nil {
		t.Fatalf("DoctorCLI failed: %v", err)
	}
	if !doc.OK || doc.MuJoCoVersion == "" {
		t.Fatalf("unexpected DoctorReport: %+v", doc)
	}

	verOk, codeOk, err := VerifyCLI(ctx, bin, testTabletopXML, VerifyOptions{
		SettleSteps:     160,
		RequiredDynamic: []string{"mug", "saucer", "apple"},
	})
	if err != nil {
		t.Fatalf("VerifyCLI valid scene failed: %v", err)
	}
	if codeOk != 0 || !verOk.Compiled || !verOk.SettledStable || !verOk.TrainingEligible || verOk.Score < 0.95 {
		t.Fatalf("expected valid scene to pass with exit 0, got exit=%d report=%+v", codeOk, verOk)
	}

	verCheat, codeCheat, err := VerifyCLI(ctx, bin, testStaticCheatXML, VerifyOptions{SettleSteps: 150})
	if err != nil {
		t.Fatalf("VerifyCLI static cheat failed to return JSON diagnosis: %v", err)
	}
	if codeCheat != 2 || verCheat.SettledStable || verCheat.TrainingEligible {
		t.Fatalf("expected static cheat exit=2 & settled_stable=false, got exit=%d report=%+v", codeCheat, verCheat)
	}
}

func TestPoolAllOperationsAndLRUHit(t *testing.T) {
	bin := requireBinary(t)
	pool, err := NewPool(bin, 2)
	if err != nil {
		t.Fatalf("NewPool failed: %v", err)
	}
	defer pool.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 0. Doctor
	doc, err := pool.Doctor(ctx)
	if err != nil {
		t.Fatalf("pool.Doctor: %v", err)
	}
	if !doc.OK {
		t.Fatalf("pool.Doctor not ok: %+v", doc)
	}

	// 1. Settle slightly elevated apple
	unsettledXML := `<mujoco model="drop_test">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <camera name="cam_front" pos="0 -0.8 0.5" xyaxes="1 0 0 0 0.55 0.83" fovy="42"/>
    <geom name="floor" type="plane" size="2 2 0.05"/>
    <body name="box_a" pos="0 0 0.11">
      <freejoint/>
      <geom type="box" size="0.04 0.04 0.04" mass="0.2" friction="0.8 0.01 0.005"/>
    </body>
  </worldbody>
</mujoco>`
	settleRep, err := pool.Settle(ctx, unsettledXML, SettleOptions{
		Steps:            400,
		RelaxPenetration: true,
	})
	if err != nil {
		t.Fatalf("pool.Settle: %v", err)
	}
	if settleRep.SettledXML == "" || settleRep.SettledCount < 1 {
		t.Fatalf("unexpected SettleReport: %+v", settleRep)
	}

	// 2. Verify (and confirm LRU cache hit across workers after warming both slots)
	var sawCacheHit bool
	for i := 0; i < 4; i++ {
		vRep, vErr := pool.Verify(ctx, testTabletopXML, VerifyOptions{
			SettleSteps:      150,
			RequiredDynamic:  []string{"mug", "saucer"},
			RequiredSupports: [][2]string{{"mug", "saucer"}},
		})
		if vErr != nil {
			t.Fatalf("pool.Verify iter %d: %v", i, vErr)
		}
		if !vRep.SettledStable || !vRep.TrainingEligible || vRep.FreeBodyCount != 3 {
			t.Fatalf("unexpected VerifyReport: %+v", vRep)
		}
		if vRep.Meta.CacheHit {
			sawCacheHit = true
		}
	}
	if !sawCacheHit {
		t.Fatalf("expected MjModel LRU cache_hit=true on repeated Verify calls")
	}

	// 3. LiftCheck: lifting mug leaves saucer stationary
	liftRep, err := pool.LiftCheck(ctx, testTabletopXML, LiftOptions{
		TargetBody:       "mug",
		StationaryBodies: []string{"saucer", "apple"},
		LiftHeightM:      0.12,
		Steps:            120,
	})
	if err != nil {
		t.Fatalf("pool.LiftCheck: %v", err)
	}
	if !liftRep.Passed || liftRep.LiftedDzM < 0.08 {
		t.Fatalf("expected LiftCheck to pass, got: %+v", liftRep)
	}
	if disp, ok := liftRep.StationaryDisplacementsM["saucer"]; !ok || disp >= 0.02 {
		t.Fatalf("expected saucer displacement < 0.02m, got %v (report=%+v)", disp, liftRep)
	}

	// 4. Randomize
	rndRep, err := pool.Randomize(ctx, testTabletopXML, RandomizeOptions{
		Count:        4,
		Seed:         42,
		XYJitterM:    0.05,
		YawJitterDeg: 20.0,
	})
	if err != nil {
		t.Fatalf("pool.Randomize: %v", err)
	}
	if len(rndRep.Variants) != 4 {
		t.Fatalf("expected 4 randomized variants, got %d (stats=%+v)", len(rndRep.Variants), rndRep.Stats)
	}
	for _, v := range rndRep.Variants {
		if v.MaxPenetrationM > 0.005 || v.XML == "" {
			t.Fatalf("invalid variant %d: pen=%f", v.Index, v.MaxPenetrationM)
		}
	}

	// 5. Spatial (forward kinematics + S-Space + mj_geomDistance)
	spRep, err := pool.Spatial(ctx, testTabletopXML, "cam_front")
	if err != nil {
		t.Fatalf("pool.Spatial: %v", err)
	}
	if !spRep.AssemblyValid || len(spRep.CollidingPairs) != 0 {
		t.Fatalf("expected valid spatial assembly, got: %+v", spRep)
	}
	mugSS, okMug := spRep.CameraSSpaceCoords["mug"]
	appleSS, okApple := spRep.CameraSSpaceCoords["apple"]
	if !okMug || !okApple || !(mugSS.Horizontal < appleSS.Horizontal) {
		t.Fatalf("expected mug left of apple in cam_front S-Space, got mug=%+v apple=%+v", mugSS, appleSS)
	}

	// 6. Step
	stepRep, err := pool.Step(ctx, testTabletopXML, StepOptions{Steps: 25})
	if err != nil {
		t.Fatalf("pool.Step: %v", err)
	}
	if stepRep.StepsRun != 25 || !stepRep.FiniteState || len(stepRep.QPos) < 21 {
		t.Fatalf("unexpected StepReport: %+v", stepRep)
	}

	// 7. Render (pure-CPU software rasterizer -> valid PNG magic header `\x89PNG\r\n\x1a\n`)
	outViews := filepath.Join(t.TempDir(), "views")
	renRep, err := pool.Render(ctx, testTabletopXML, RenderOptions{
		Cameras:       []string{"cam_overview", "cam_front"},
		Width:         320,
		Height:        240,
		OutDir:        outViews,
		IncludeBase64: true,
	})
	if err != nil {
		t.Fatalf("pool.Render: %v", err)
	}
	if len(renRep.Renders) < 2 {
		t.Fatalf("expected >=2 rendered views, got %+v", renRep)
	}
	for _, img := range renRep.Renders {
		rawPNG, decErr := base64.StdEncoding.DecodeString(img.PNGBase64)
		if decErr != nil || len(rawPNG) < 64 || string(rawPNG[:8]) != "\x89PNG\r\n\x1a\n" {
			t.Fatalf("invalid PNG base64 for camera %s (err=%v len=%d)", img.Camera, decErr, len(rawPNG))
		}
		if img.Path != "" {
			diskBytes, rErr := os.ReadFile(img.Path)
			if rErr != nil || len(diskBytes) != len(rawPNG) {
				t.Fatalf("expected PNG written to %s", img.Path)
			}
		}
	}
}

func TestPoolFaultToleranceCrashAndSyntaxRecovery(t *testing.T) {
	bin := requireBinary(t)
	pool, err := NewPool(bin, 2)
	if err != nil {
		t.Fatalf("NewPool failed: %v", err)
	}
	defer pool.Close()

	ctx := context.Background()

	// 1. Malformed XML must return a structured error without crashing or poisoning the worker.
	_, badErr := pool.Verify(ctx, "<mujoco><broken_unclosed>", VerifyOptions{SettleSteps: 10})
	if badErr == nil {
		t.Fatalf("expected error for malformed XML")
	}

	// 2. Forcibly kill one underlying `mjbin serve` OS process to simulate a sudden OOM/SIGKILL crash,
	// and verify that the pool transparently respawns a healthy worker with zero NDJSON desync.
	w := <-pool.slots
	if w != nil && w.cmd != nil && w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
		_, _ = w.cmd.Process.Wait()
	}
	pool.slots <- w

	for i := 0; i < 6; i++ {
		rep, vErr := pool.Verify(ctx, testTabletopXML, VerifyOptions{SettleSteps: 50})
		if vErr != nil || !rep.SettledStable {
			t.Fatalf("post-crash recovery call %d failed: err=%v rep=%+v", i, vErr, rep)
		}
	}

	// 3. Expired context must return context.DeadlineExceeded cleanly without breaking subsequent calls.
	expiredCtx, cancel := context.WithTimeout(ctx, 1*time.Nanosecond)
	time.Sleep(1 * time.Millisecond)
	cancel()
	_, ctxErr := pool.Verify(expiredCtx, testTabletopXML, VerifyOptions{SettleSteps: 50})
	if !errors.Is(ctxErr, context.Canceled) && !errors.Is(ctxErr, context.DeadlineExceeded) {
		t.Fatalf("expected context error, got %v", ctxErr)
	}

	repAfter, err := pool.Verify(ctx, testTabletopXML, VerifyOptions{SettleSteps: 80})
	if err != nil || !repAfter.SettledStable {
		t.Fatalf("pool broken after canceled context: err=%v rep=%+v", err, repAfter)
	}
}

func TestPoolHighConcurrencyGoroutines(t *testing.T) {
	bin := requireBinary(t)
	workers := runtime.NumCPU()
	if workers > 8 {
		workers = 8
	}
	pool, err := NewPool(bin, workers)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	defer pool.Close()

	const goroutines = 32
	const itersPerG = 6
	var wg sync.WaitGroup
	var errCount atomic.Int32

	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()

	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for k := 0; k < itersPerG; k++ {
				if (gid+k)%2 == 0 {
					rep, vErr := pool.Verify(ctx, testTabletopXML, VerifyOptions{SettleSteps: 60})
					if vErr != nil || !rep.SettledStable {
						errCount.Add(1)
						return
					}
				} else {
					sRep, sErr := pool.Step(ctx, testTabletopXML, StepOptions{Steps: 10})
					if sErr != nil || !sRep.FiniteState || sRep.StepsRun != 10 {
						errCount.Add(1)
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	if failed := errCount.Load(); failed != 0 {
		t.Fatalf("%d goroutines encountered unexpected errors under concurrent load", failed)
	}
}

func BenchmarkPoolVerifyCached(b *testing.B) {
	bin := requireBinary(b)
	workers := runtime.NumCPU()
	pool, err := NewPool(bin, workers)
	if err != nil {
		b.Fatalf("NewPool: %v", err)
	}
	defer pool.Close()

	ctx := context.Background()
	// Warm up model cache across workers
	for i := 0; i < workers*2; i++ {
		if _, err := pool.Verify(ctx, testTabletopXML, VerifyOptions{SettleSteps: 150}); err != nil {
			b.Fatalf("warmup failed: %v", err)
		}
	}

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			rep, err := pool.Verify(ctx, testTabletopXML, VerifyOptions{SettleSteps: 150})
			if err != nil || !rep.SettledStable {
				b.Fatalf("Verify failed: err=%v rep=%+v", err, rep)
			}
		}
	})
}

func BenchmarkPoolStep(b *testing.B) {
	bin := requireBinary(b)
	workers := runtime.NumCPU()
	pool, err := NewPool(bin, workers)
	if err != nil {
		b.Fatalf("NewPool: %v", err)
	}
	defer pool.Close()

	ctx := context.Background()
	for i := 0; i < workers*2; i++ {
		if _, err := pool.Step(ctx, testTabletopXML, StepOptions{Steps: 10}); err != nil {
			b.Fatalf("warmup failed: %v", err)
		}
	}

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			rep, err := pool.Step(ctx, testTabletopXML, StepOptions{Steps: 10})
			if err != nil || !rep.FiniteState {
				b.Fatalf("Step failed: err=%v rep=%+v", err, rep)
			}
		}
	})
}
