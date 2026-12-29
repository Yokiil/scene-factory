package mjclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// CLIExitError is returned when one-shot `mjbin` execution fails with a non-zero exit code
// and stdout did not contain a valid JSON report (e.g., exit code 1 syntax/argument error).
type CLIExitError struct {
	ExitCode int
	Stderr   string
	Err      error
}

func (e *CLIExitError) Error() string {
	if e.Stderr != "" {
		return fmt.Sprintf("mjbin exited with code %d: %s", e.ExitCode, strings.TrimSpace(e.Stderr))
	}
	return fmt.Sprintf("mjbin exited with code %d: %v", e.ExitCode, e.Err)
}

func (e *CLIExitError) Unwrap() error { return e.Err }

// FindBinary locates the standalone `mjbin` executable using the following priority:
//  1. Explicit `explicitPath` argument (if non-empty)
//  2. `MJBIN_PATH` environment variable
//  3. Local build/distribution directories (`outputs/mjbin_dist/`, `./bin/`, current working dir,
//     executable directory, or ancestor repository `outputs/mjbin_dist/`)
//  4. System `PATH` (`exec.LookPath`)
func FindBinary(explicitPath string) (string, error) {
	if p := strings.TrimSpace(explicitPath); p != "" {
		abs, err := filepath.Abs(p)
		if err == nil && isRegularFile(abs) {
			return abs, nil
		}
		if lp, err := exec.LookPath(p); err == nil {
			return lp, nil
		}
		return "", fmt.Errorf("mjclient: specified mjbin binary not found: %q", p)
	}

	if envPath := strings.TrimSpace(os.Getenv("MJBIN_PATH")); envPath != "" {
		abs, err := filepath.Abs(envPath)
		if err == nil && isRegularFile(abs) {
			return abs, nil
		}
		return "", fmt.Errorf("mjclient: MJBIN_PATH points to missing file: %q", envPath)
	}

	names := candidateBinaryNames()
	searchDirs := candidateSearchDirs()
	for _, dir := range searchDirs {
		for _, name := range names {
			cand := filepath.Join(dir, name)
			if isRegularFile(cand) {
				if abs, err := filepath.Abs(cand); err == nil {
					return abs, nil
				}
				return cand, nil
			}
		}
	}

	for _, name := range names {
		if lp, err := exec.LookPath(name); err == nil {
			return lp, nil
		}
	}

	return "", errors.New("mjclient: mjbin binary not found (pass explicit binPath, set MJBIN_PATH, or place mjbin in outputs/mjbin_dist/ or PATH)")
}

func candidateBinaryNames() []string {
	if runtime.GOOS == "windows" {
		return []string{"mjbin.exe", "mjbin-windows-amd64.exe", "mjbin"}
	}
	if runtime.GOOS == "darwin" {
		return []string{"mjbin", fmt.Sprintf("mjbin-darwin-%s", runtime.GOARCH)}
	}
	return []string{"mjbin", fmt.Sprintf("mjbin-linux-%s", runtime.GOARCH)}
}

func candidateSearchDirs() []string {
	seen := make(map[string]struct{})
	var dirs []string
	add := func(d string) {
		if d == "" {
			return
		}
		clean := filepath.Clean(d)
		if _, ok := seen[clean]; !ok {
			seen[clean] = struct{}{}
			dirs = append(dirs, clean)
		}
	}

	if cwd, err := os.Getwd(); err == nil {
		add(cwd)
		add(filepath.Join(cwd, "bin"))
		cur := cwd
		for i := 0; i < 5; i++ {
			add(filepath.Join(cur, "outputs", "mjbin_dist"))
			add(filepath.Join(cur, "native", "mjbin", "build"))
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		add(exeDir)
		add(filepath.Join(exeDir, "bin"))
	}
	return dirs
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// RunCLI executes a one-shot `mjbin <subcommand>` subprocess, optionally piping `stdinXML`
// on standard input when `stdinXML` is non-empty (passing `"-"` as the XML source argument).
// Note: exit code `2` indicates a completed physics/geometry failure diagnosis whose JSON
// report is still emitted on stdout and parsed normally.
func RunCLI[T any](ctx context.Context, binPath string, subcommand string, stdinXML string, extraArgs []string) (*T, int, error) {
	resolved, err := FindBinary(binPath)
	if err != nil {
		return nil, -1, err
	}
	args := make([]string, 0, 2+len(extraArgs))
	args = append(args, subcommand)
	if stdinXML != "" {
		args = append(args, "-")
	}
	args = append(args, extraArgs...)

	cmd := exec.CommandContext(ctx, resolved, args...)
	if stdinXML != "" {
		cmd.Stdin = strings.NewReader(stdinXML)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	runErr := cmd.Run()
	exitCode := 0
	if runErr != nil {
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			return nil, -1, fmt.Errorf("mjclient: failed to run %s %s: %w", resolved, subcommand, runErr)
		}
	}

	raw := bytes.TrimSpace(stdout.Bytes())
	if len(raw) > 0 && (exitCode == 0 || exitCode == 2) {
		var out T
		if uErr := json.Unmarshal(raw, &out); uErr == nil {
			return &out, exitCode, nil
		}
	}
	if runErr != nil {
		return nil, exitCode, &CLIExitError{
			ExitCode: exitCode,
			Stderr:   stderr.String(),
			Err:      runErr,
		}
	}
	var out T
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, exitCode, fmt.Errorf("mjclient: invalid JSON from mjbin %s: %w (raw=%q)", subcommand, err, truncateBytes(raw, 240))
	}
	return &out, exitCode, nil
}

// DoctorCLI runs `mjbin doctor` once and returns the binary health report.
func DoctorCLI(ctx context.Context, binPath string) (*DoctorReport, error) {
	rep, _, err := RunCLI[DoctorReport](ctx, binPath, "doctor", "", nil)
	return rep, err
}

// VerifyCLI runs one-shot `mjbin verify -` with XML passed over stdin (zero temp files).
func VerifyCLI(ctx context.Context, binPath string, xml string, opts VerifyOptions) (*VerifyReport, int, error) {
	var args []string
	if opts.SettleSteps > 0 {
		args = append(args, "--steps", strconv.Itoa(opts.SettleSteps))
	}
	if opts.AllowStatic {
		args = append(args, "--allow-static")
	}
	if len(opts.RequiredDynamic) > 0 {
		args = append(args, "--require-dynamic", strings.Join(opts.RequiredDynamic, ","))
	}
	for _, pair := range opts.RequiredSupports {
		if pair[0] != "" && pair[1] != "" {
			args = append(args, "--require-support", pair[0]+":"+pair[1])
		}
	}
	return RunCLI[VerifyReport](ctx, binPath, "verify", xml, args)
}

func truncateBytes(b []byte, limit int) string {
	if len(b) <= limit {
		return string(b)
	}
	return string(b[:limit]) + "..."
}
