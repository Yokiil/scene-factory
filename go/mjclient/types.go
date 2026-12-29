// Package mjclient provides a zero-dependency, concurrency-safe Go client SDK
// for the standalone static C++ MuJoCo physics engine (`mjbin`).
//
// It supports both persistent `mjbin serve` worker pools (sub-millisecond
// NDJSON IPC with in-memory `mjVFS` loading and `MjModel` LRU caching) and
// one-shot CLI helpers across all operations: `doctor`, `verify`, `settle`,
// `lift-check`, `randomize`, `spatial`, `step`, and `render`.
package mjclient

import "encoding/json"

// RequestEnvelope is the NDJSON request frame sent to `mjbin serve` on stdin.
type RequestEnvelope struct {
	ID      string `json:"id"`
	Op      string `json:"op"`
	XML     string `json:"xml,omitempty"`
	XMLPath string `json:"xml_path,omitempty"`
	Params  any    `json:"params,omitempty"`
}

// ResponseEnvelope is the NDJSON response frame returned by `mjbin serve` on stdout.
type ResponseEnvelope struct {
	ID        string          `json:"id"`
	OK        bool            `json:"ok"`
	Op        string          `json:"op,omitempty"`
	ElapsedUs int64           `json:"elapsed_us,omitempty"`
	CacheHit  bool            `json:"cache_hit,omitempty"`
	Error     string          `json:"error,omitempty"`
	Result    json.RawMessage `json:"result,omitempty"`
}

// CallMetadata exposes server-side execution timing and LRU model-cache status.
type CallMetadata struct {
	ElapsedUs int64 `json:"elapsed_us,omitempty"`
	CacheHit  bool  `json:"cache_hit,omitempty"`
}

// DoctorReport summarizes binary health, linked MuJoCo version, and build portability.
type DoctorReport struct {
	OK            bool         `json:"ok"`
	Version       string       `json:"version"`
	MuJoCoVersion string       `json:"mujoco_version"`
	StaticBuild   bool         `json:"static_build"`
	CPUThreads    int          `json:"cpu_threads"`
	Meta          CallMetadata `json:"-"`
}

// VerifyOptions configures Physics Review V2 (`op = "verify"`).
type VerifyOptions struct {
	SettleSteps      int         `json:"settle_steps,omitempty"`
	PenetrationTolM  float64     `json:"penetration_tol_m,omitempty"`
	DisplacementTolM float64     `json:"displacement_tol_m,omitempty"`
	SpeedTolMps      float64     `json:"speed_tol_mps,omitempty"`
	AllowStatic      bool        `json:"allow_static,omitempty"`
	PreviewOnly      bool        `json:"preview_only,omitempty"`
	RequiredDynamic  []string    `json:"required_dynamic,omitempty"`
	RequiredSupports [][2]string `json:"required_supports,omitempty"`
}

// StaticOverlap records an interpenetrating pair of independent static fixtures.
type StaticOverlap struct {
	Bodies       []string `json:"bodies"`
	PenetrationM float64  `json:"penetration_m"`
}

// MovedBody records significant drift or residual speed during settling.
type MovedBody struct {
	Body          string     `json:"body"`
	InitialPos    [3]float64 `json:"initial_pos"`
	FinalPos      [3]float64 `json:"final_pos"`
	DisplacementM float64    `json:"displacement_m"`
	FinalSpeedMps float64    `json:"final_speed_mps"`
}

// VerifyReport mirrors `scene_factory.core.verifier.VerificationReport` (Physics Review V2).
type VerifyReport struct {
	Compiled               bool            `json:"compiled"`
	PhysicsReviewVersion   int             `json:"physics_review_version"`
	XMLSHA256              string          `json:"xml_sha256"`
	Error                  string          `json:"error,omitempty"`
	BodyCount              int             `json:"body_count"`
	FreeBodyCount          int             `json:"free_body_count"`
	FreeBodyNames          []string        `json:"free_body_names"`
	SettleSteps            int             `json:"settle_steps"`
	SimTimeS               float64         `json:"sim_time_s"`
	FiniteState            bool            `json:"finite_state"`
	SolverWarnings         []string        `json:"solver_warnings,omitempty"`
	InitialContactCount    int             `json:"initial_contact_count"`
	InitialMaxPenetrationM float64         `json:"initial_max_penetration_m"`
	FinalMaxPenetrationM   float64         `json:"final_max_penetration_m"`
	MaxDisplacementM       float64         `json:"max_displacement_m"`
	MaxLinearSpeedMps      float64         `json:"max_linear_speed_mps"`
	FallenBodies           []string        `json:"fallen_bodies"`
	MovedBodies            []MovedBody     `json:"moved_bodies,omitempty"`
	StaticOverlaps         []StaticOverlap `json:"static_overlaps"`
	ContactPairs           [][]string      `json:"contact_pairs"`
	SupportPairs           [][]string      `json:"support_pairs"`
	SettledStable          bool            `json:"settled_stable"`
	TrainingEligible       bool            `json:"training_eligible"`
	Score                  float64         `json:"score"`
	FailureReasons         []string        `json:"failure_reasons"`
	Meta                   CallMetadata    `json:"-"`
}

// SettleOptions configures 3-stage 6-DoF Drop-and-Settle (`op = "settle"`).
type SettleOptions struct {
	Steps            int      `json:"steps,omitempty"`
	MaxDropM         float64  `json:"max_drop_m,omitempty"`
	RelaxPenetration bool     `json:"relax_penetration,omitempty"`
	TargetBodies     []string `json:"target_bodies,omitempty"`
	OutPath          string   `json:"out,omitempty"`
}

// SettledBodyPose describes a single body's baked equilibrium pose.
type SettledBodyPose struct {
	Body     string     `json:"body"`
	PosM     [3]float64 `json:"pos_m"`
	QuatWXYZ [4]float64 `json:"quat_wxyz"`
	ShiftM   float64    `json:"shift_m"`
}

// SettleReport contains the settled XML and per-body pose displacement summary.
type SettleReport struct {
	OK                   bool              `json:"ok"`
	Error                string            `json:"error,omitempty"`
	SettledCount         int               `json:"settled_count"`
	StepsRun             int               `json:"steps_run"`
	MaxDisplacementM     float64           `json:"max_displacement_m"`
	FinalMaxPenetrationM float64           `json:"final_max_penetration_m"`
	RolledBackFalls      []string          `json:"rolled_back_falls"`
	Bodies               []SettledBodyPose `json:"bodies"`
	SettledXML           string            `json:"settled_xml"`
	Meta                 CallMetadata      `json:"-"`
}

// LiftOptions configures generalized-force vertical lift-separation testing (`op = "lift_check"`).
type LiftOptions struct {
	TargetBody       string   `json:"target_body"`
	CarriedBodies    []string `json:"carried_bodies,omitempty"`
	StationaryBodies []string `json:"stationary_bodies,omitempty"`
	LiftHeightM      float64  `json:"lift_height_m,omitempty"`
	Steps            int      `json:"steps,omitempty"`
}

// LiftReport captures vertical lift separation results.
type LiftReport struct {
	Passed                   bool               `json:"passed"`
	TargetBody               string             `json:"target_body"`
	LiftedDzM                float64            `json:"lifted_dz_m"`
	StationaryDisplacementsM map[string]float64 `json:"stationary_displacements_m"`
	CarriedDzM               map[string]float64 `json:"carried_dz_m"`
	Failures                 []string           `json:"failures"`
	Meta                     CallMetadata       `json:"-"`
}

// RandomizeOptions configures single-compile Joint + annealed Gibbs randomization (`op = "randomize"`).
type RandomizeOptions struct {
	Count                int       `json:"count,omitempty"`
	Seed                 int64     `json:"seed,omitempty"`
	XYJitterM            float64   `json:"xy_jitter_m,omitempty"`
	YawJitterDeg         float64   `json:"yaw_jitter_deg,omitempty"`
	MassScaleRange       []float64 `json:"mass_scale_range,omitempty"`
	FrictionRange        []float64 `json:"friction_scale_range,omitempty"`
	PenetrationTolM      float64   `json:"penetration_tol_m,omitempty"`
	MaxAttemptsPerSample int       `json:"max_attempts_per_sample,omitempty"`
	OutDir               string    `json:"out_dir,omitempty"`
}

// BodyPose holds 3D position and WXYZ quaternion in world or local frame.
type BodyPose struct {
	PosM     [3]float64 `json:"pos_m"`
	QuatWXYZ [4]float64 `json:"quat_wxyz"`
}

// RandomizeStats summarizes sampling efficiency and native compile count.
type RandomizeStats struct {
	Requested        int      `json:"requested"`
	Generated        int      `json:"generated"`
	RequestedCount   int      `json:"requested_count,omitempty"`
	GeneratedCount   int      `json:"generated_count,omitempty"`
	ValidCount       int      `json:"valid_count,omitempty"`
	GibbsUsed        int      `json:"gibbs_used"`
	NativeCompiles   int      `json:"native_compiles,omitempty"`
	PatchedChecks    int      `json:"patched_checks,omitempty"`
	RandomizedBodies []string `json:"randomized_bodies,omitempty"`
}

// RandomizedVariant represents one collision-free randomized scene variant.
type RandomizedVariant struct {
	Index           int                 `json:"index"`
	Seed            int64               `json:"seed"`
	XMLSHA256       string              `json:"xml_sha256"`
	MaxPenetrationM float64             `json:"max_penetration_m"`
	AttemptsUsed    int                 `json:"attempts_used,omitempty"`
	Valid           bool                `json:"valid,omitempty"`
	Poses           map[string]BodyPose `json:"poses"`
	XML             string              `json:"xml"`
}

// RandomizeReport returns generation statistics and all accepted scene variants.
type RandomizeReport struct {
	Stats    RandomizeStats      `json:"stats"`
	Variants []RandomizedVariant `json:"variants"`
	Meta     CallMetadata        `json:"-"`
}

// SpatialOptions configures forward-kinematics + S-Space + mj_geomDistance analysis (`op = "spatial"`).
type SpatialOptions struct {
	Camera          string  `json:"camera,omitempty"`
	PenetrationTolM float64 `json:"penetration_tol_m,omitempty"`
}

// SpatialBodyInfo describes world-frame pose and axis-aligned bounds of a body.
type SpatialBodyInfo struct {
	WorldPosM     [3]float64 `json:"world_pos_m"`
	WorldQuatWXYZ [4]float64 `json:"world_quat_wxyz"`
	AABBMinM      [3]float64 `json:"aabb_min_m"`
	AABBMaxM      [3]float64 `json:"aabb_max_m"`
	Dynamic       bool       `json:"dynamic"`
}

// SSpaceCoord stores camera-frame S-Space coordinates (`+right`, `+down`, `+near`).
type SSpaceCoord struct {
	Horizontal float64 `json:"horizontal"`
	Vertical   float64 `json:"vertical"`
	Distance   float64 `json:"distance"`
}

// PairDistance records signed geom distance and contact status between two bodies.
type PairDistance struct {
	BodyA           string  `json:"body_a"`
	BodyB           string  `json:"body_b"`
	SignedDistanceM float64 `json:"signed_distance_m"`
	PenetrationM    float64 `json:"penetration_m"`
	Status          string  `json:"status"`
}

// SpatialReport contains exact forward-kinematics world poses, S-Space coordinates, and pair distances.
type SpatialReport struct {
	AssemblyValid      bool                       `json:"assembly_valid"`
	CameraUsed         string                     `json:"camera_used"`
	Bodies             map[string]SpatialBodyInfo `json:"bodies"`
	CameraSSpaceCoords map[string]SSpaceCoord     `json:"camera_sspace_coords"`
	Pairs              []PairDistance             `json:"pairs"`
	CollidingPairs     []PairDistance             `json:"colliding_pairs"`
	FloatingBodies     []string                   `json:"floating_bodies"`
	Meta               CallMetadata               `json:"-"`
}

// StepOptions configures high-frequency RL / rollout stepping (`op = "step"`).
type StepOptions struct {
	Steps int       `json:"steps,omitempty"`
	QPos  []float64 `json:"qpos,omitempty"`
	QVel  []float64 `json:"qvel,omitempty"`
	Ctrl  []float64 `json:"ctrl,omitempty"`
}

// StepReport returns post-step state vectors, body poses, and contact penetration.
type StepReport struct {
	StepsRun        int                 `json:"steps_run"`
	SimTimeS        float64             `json:"sim_time_s"`
	FiniteState     bool                `json:"finite_state"`
	QPos            []float64           `json:"qpos"`
	QVel            []float64           `json:"qvel"`
	BodyPoses       map[string]BodyPose `json:"body_poses"`
	MaxPenetrationM float64             `json:"max_penetration_m"`
	Meta            CallMetadata        `json:"-"`
}

// RenderOptions configures zero-OpenGL pure-CPU software rasterization (`op = "render"`).
type RenderOptions struct {
	Cameras       []string `json:"cameras,omitempty"`
	Width         int      `json:"width,omitempty"`
	Height        int      `json:"height,omitempty"`
	SettleSteps   int      `json:"settle_steps,omitempty"`
	OutDir        string   `json:"out_dir,omitempty"`
	IncludeBase64 bool     `json:"include_base64,omitempty"`
}

// RenderedImage describes one rendered camera view.
type RenderedImage struct {
	Camera    string `json:"camera"`
	Width     int    `json:"width"`
	Height    int    `json:"height"`
	SHA256    string `json:"sha256,omitempty"`
	Path      string `json:"path,omitempty"`
	PNGBase64 string `json:"png_base64,omitempty"`
}

// RenderReport returns CPU-rasterized views for the requested cameras.
type RenderReport struct {
	Compiled      bool            `json:"compiled"`
	Renderer      string          `json:"renderer,omitempty"`
	TriangleCount int             `json:"triangle_count,omitempty"`
	Renders       []RenderedImage `json:"renders"`
	Meta          CallMetadata    `json:"-"`
}
