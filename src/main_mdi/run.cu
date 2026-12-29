/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Run simulation according to the inputs in the run.in file.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "cohesive.cuh"
#include "force/force.cuh"
#include "integrate/ensemble.cuh"
#include "integrate/integrate.cuh"
#include "measure/measure.cuh"
#include "measure/modify/deform.cuh"
#include "minimize/minimize.cuh"
#include "model/box.cuh"
#include "model/local_atoms.cuh"
#include "model/read_xyz.cuh"
#include "phonon/hessian.cuh"
#include "phonon/nep_hessian_command.cuh"
#include "replicate.cuh"
#include "run.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include "velocity.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

static void check_initialization_order(const RunInput& run_input);

static __global__ void find_max_speed_squared(int n, const double* velocity, double* result)
{
  const int tid = threadIdx.x;
  __shared__ double maximum[1024];
  double value = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const double vx = velocity[i];
    const double vy = velocity[i + n];
    const double vz = velocity[i + 2 * n];
    value = fmax(value, vx * vx + vy * vy + vz * vz);
  }
  maximum[tid] = value;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset /= 2) {
    if (tid < offset)
      maximum[tid] = fmax(maximum[tid], maximum[tid + offset]);
    __syncthreads();
  }
  if (tid == 0)
    *result = maximum[0];
}

static double calculate_time_step(
  const Local_Atom_Range& atoms,
  double max_distance,
  double initial_step,
  GPU_Vector<double>* max_v2)
{
  for (auto local_atoms : atoms) {
    const auto& atom = local_atoms.atom;
    if (!atom.number_of_atoms)
      continue;
    find_max_speed_squared<<<1, 1024, 0, local_atoms.stream>>>(
      atom.number_of_atoms, atom.velocity_per_atom.data(), max_v2[local_atoms.index].data());
    GPU_CHECK_KERNEL
  }
  double single;
  const auto* values = atoms.read_partials(max_v2, &single, 1);
  const double maximum = *std::max_element(values, values + atoms.size());
  return maximum > 0.0 ? std::min(initial_step, max_distance / sqrt(maximum)) : initial_step;
}

static void
parse_velocity(const std::vector<std::string>& tokens, double& initial_temperature, int& seed)
{
  const int num_param = tokens.size();
  if (!(num_param == 2 || num_param == 4)) {
    PRINT_INPUT_ERROR("velocity should have 1 or 3 parameters.\n");
  }

  if (!is_valid_real(tokens[1], &initial_temperature)) {
    PRINT_INPUT_ERROR("initial temperature should be a real number.\n");
  }
  if (initial_temperature <= 0.0) {
    PRINT_INPUT_ERROR("initial temperature should be a positive number.\n");
  }

  if (num_param == 4) {
    if (tokens[2] != "seed") {
      PRINT_INPUT_ERROR("The second parameter for velocity should be 'seed'.\n");
    }
    if (!is_valid_int(tokens[3], &seed) || seed <= 0) {
      PRINT_INPUT_ERROR("seed should be a positive integer.\n");
    }
  }
}

Run::Run(const RunInput& run_input) : Run(run_input, false) {}

Run::Run(const RunInput& run_input, bool skip_run_commands)
{
  skip_run_commands_ = skip_run_commands;

  print_line_1();
  printf("Started initializing positions and related parameters.\n");
  fflush(stdout);
  print_line_2();

  const auto& lines = run_input.lines();
  size_t first = 0;
  while (first < lines.size() && lines[first].tokens.empty())
    ++first;
  has_replicate_ = first < lines.size() && lines[first].tokens[0] == "replicate";
  if (has_replicate_)
    parse_replicate(lines[first++].tokens, replicate_size_);

  int has_velocity_in_xyz = 0;
  initialize_position(run_input, has_velocity_in_xyz, box_, group_, atom_);
  first_potential_filename_ = get_first_potential_filename(run_input);

  if (has_replicate_) {
    Replicate(replicate_size_, box_, atom_, group_);
  }

  if (atom_.number_of_atoms < 2) {
    PRINT_INPUT_ERROR("Number of atoms should >= 2.");
  }

  const auto* velocity = run_input.find_first("velocity");
  double temperature = 300.0;
  int seed = 0;
  if (velocity)
    parse_velocity(velocity->tokens, temperature, seed);

  if (has_velocity_in_xyz) {
    printf("Initialized velocities with data in model.xyz.\n");
  } else {
    velocity_.initialize_cpu(temperature, atom_, seed > 0, seed);
    printf(
      "Initialized velocities with %s T = %g K.\n", velocity ? "input" : "default", temperature);
  }

  allocate_memory_gpu(group_, atom_, thermo_);

  print_line_1();
  printf("Finished initializing positions and related parameters.\n");
  fflush(stdout);
  print_line_2();

  if (!skip_run_commands_) {
    check_initialization_order(run_input);
  }

  execute_run_in(run_input, first);
}

void Run::execute_run_in(const RunInput& run_input, size_t first)
{
  print_line_1();
  printf("Started executing the commands in run.in.\n");
  fflush(stdout);
  print_line_2();

  const auto& lines = run_input.lines();
  for (size_t i = first; i < lines.size(); ++i) {
    const auto& tokens = lines[i].tokens;
    if (tokens.empty() || tokens[0] == "velocity")
      continue;
    if (tokens[0] == "potential" && tokens.size() >= 2) {
      auto potential = tokens;
      potential[1] = get_compact_nep_filename(tokens[1]);
      parse_one_keyword(potential, run_input);
    } else {
      parse_one_keyword(tokens, run_input);
    }
  }

  force_.check_potential_mode();
  // In MDI mode the integrator/ensemble is intentionally kept alive so that the
  // MDI command loop can drive single steps (see mdi_initialize_for_mdi()).
  if (!skip_run_commands_ && integrate_.has_ensemble()) {
    PRINT_INPUT_ERROR("The last ensemble is not followed by a run.");
  }

  print_line_1();
  printf("Finished executing the commands in run.in.\n");
  fflush(stdout);
  print_line_2();
}

void Run::compute_force()
{
  if (is_pimd(integrate_.get_type())) {
    for (int k = 0; k < integrate_.get_number_of_beads(); ++k) {
      force_.compute(
        atom_.number_of_atoms,
        box_,
        atom_.position_beads[k],
        atom_.type,
        group_,
        atom_.potential_beads[k],
        atom_.force_beads[k],
        atom_.virial_beads[k]);
    }
  } else {
    force_.compute(box_, atom_, group_);
  }
}

using RunClock = std::chrono::steady_clock;

static void add_elapsed_time(RunClock::time_point& start, RunClock::duration& elapsed)
{
  const auto now = RunClock::now();
  elapsed += now - start;
  start = now;
}

static void
print_run_section(const char* name, RunClock::duration elapsed, int steps, double inverse_seconds)
{
  const double seconds = std::chrono::duration<double>(elapsed).count();
  printf(
    "%-17s%18.4e%15.4e%13.2f\n",
    name,
    seconds,
    seconds * 1000.0 / steps,
    seconds * 100.0 * inverse_seconds);
}

static void print_run_performance(
  int atoms,
  int steps,
  double simulated_fs,
  RunClock::duration total,
  RunClock::duration force,
  RunClock::duration integration,
  RunClock::duration measurement)
{
  const auto other = total - force - integration - measurement;
  const char* line = "---------------------------------------------------------------";
  const double seconds = std::chrono::duration<double>(total).count();
  const double inverse_seconds = seconds > 0.0 ? 1.0 / seconds : 0.0;

  printf(
    "Run performance: %d atom%s, %d step%s, 1 GPU\n",
    atoms,
    atoms == 1 ? "" : "s",
    steps,
    steps == 1 ? "" : "s");
  puts(line);
  printf("%-17s%18s%15s%13s\n", "Section", "Wall time (s)", "ms/step", "% Total");
  puts(line);
  print_run_section("Force", force, steps, inverse_seconds);
  print_run_section("Integration", integration, steps, inverse_seconds);
  print_run_section("Measurement", measurement, steps, inverse_seconds);
  print_run_section("Other", other, steps, inverse_seconds);
  puts(line);
  print_run_section("Total", total, steps, inverse_seconds);
  puts(line);
  printf(
    "%-17s%18.4e atom*step/s\n",
    "Throughput",
    static_cast<double>(atoms) * steps * inverse_seconds);
  printf(
    "%-17s%18.4e ns/day\n", "Simulation speed", simulated_fs * 1.0e-6 * 86400.0 * inverse_seconds);
}

void Run::perform_a_run(const int number_of_steps)
{
  const bool adaptive_time_step = max_distance_per_step_ > 0.0;
  const auto type = integrate_.get_type();
  if (
    adaptive_time_step && (type == EnsembleType::MTTK || type == EnsembleType::NPT_QTB ||
                           type == EnsembleType::NPHUG || type == EnsembleType::MSST)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by MTTK, NPT-QTB, NPHug, or MSST.");
  }
  if (
    adaptive_time_step &&
    (type == EnsembleType::NVT_QTB || type == EnsembleType::TI_AS || type == EnsembleType::TI_RS)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by NVT-QTB, TI_AS, or TI_RS.");
  }
  force_.request_neighbors(integrate_.neighbor_cutoff());
  integrate_.initialize(time_step_, atom_, box_, group_);
  measure_.pre_run(
    number_of_steps, time_step_, adaptive_time_step, integrate_, group_, atom_, box_, force_);

  const auto atoms = make_atom_range(atom_);
  compute_force();
  atoms.update_unwrapped_position(box_);
  measure_.setup_force(time_step_, integrate_, group_, atom_, box_, force_);

  const double initial_time_step = time_step_;
  const int progress_interval = std::max(1, number_of_steps / 10);
  if (adaptive_time_step && max_v2_.empty()) {
    max_v2_.resize(atoms.size());
    for (auto local_atoms : atoms)
      max_v2_[local_atoms.index].resize(1);
  }

  RunClock::duration force_time{}, integration_time{}, measurement_time{};
  const double initial_time = global_time_;
  const auto time_begin = RunClock::now();

  for (int step = 0; step < number_of_steps; ++step) {
    auto start = RunClock::now();
    measure_.plan(step);
    add_elapsed_time(start, measurement_time);

    velocity_.correct_velocity(step, group_, atoms);

    if (adaptive_time_step)
      time_step_ =
        calculate_time_step(atoms, max_distance_per_step_, initial_time_step, max_v2_.data());
    global_time_ += time_step_;

    integrate_.compute1(time_step_, step, number_of_steps, group_, box_, atom_, thermo_);
    add_elapsed_time(start, integration_time);

    measure_.post_integrate1(step, time_step_, integrate_, group_, atom_, box_, force_);
    add_elapsed_time(start, measurement_time);

    force_.advance_temperature();
    add_elapsed_time(start, force_time);

    measure_.pre_force(number_of_steps, step, time_step_, integrate_, group_, atom_, box_, force_);
    add_elapsed_time(start, measurement_time);

    compute_force();
    add_elapsed_time(start, force_time);

    atoms.update_unwrapped_position(box_);
    add_elapsed_time(start, integration_time);

    measure_.post_force(step, time_step_, integrate_, group_, atom_, box_, force_);
    add_elapsed_time(start, measurement_time);

    integrate_.compute2(time_step_, step, number_of_steps, group_, box_, atom_, thermo_, force_);
    atoms.update_unwrapped_position(box_);
    add_elapsed_time(start, integration_time);

    measure_.end_of_step(
      number_of_steps, step, global_time_, integrate_, group_, atom_, box_, thermo_, force_);
    add_elapsed_time(start, measurement_time);

    if ((step + 1) % progress_interval == 0) {
      printf("    %d steps completed.\n", step + 1);
      fflush(stdout);
    }
  }

  auto output_start = RunClock::now();
  measure_.finish_output();
  add_elapsed_time(output_start, measurement_time);
  if (gpu_error_check()) {
    CHECK(gpuStreamSynchronize(nullptr));
    check_gpu_errors();
  }
  print_line_1();
  const auto total = RunClock::now() - time_begin;
  print_run_performance(
    atom_.number_of_atoms,
    number_of_steps,
    (global_time_ - initial_time) * TIME_UNIT_CONVERSION,
    total,
    force_time,
    integration_time,
    measurement_time);
  print_line_2();

  measure_.post_run(number_of_steps, time_step_, integrate_, atom_, box_);

  force_.request_neighbors(0.0);
  integrate_.finalize(atom_, box_);
  velocity_.finalize();
  max_distance_per_step_ = 0.0;
}

void Run::parse_one_keyword(const std::vector<std::string>& tokens, const RunInput& run_input)
{
  if (tokens[0] == "replicate") {
    PRINT_INPUT_ERROR("replicate must be the first effective command.");
  }

#ifdef GPUMD_WPE_ENABLED
  force_.wpe_process_command(tokens, atom_.number_of_atoms);
#endif

  if (tokens[0] == "potential") {
    force_.parse_potential(tokens, box_, atom_, run_input);
  } else if (tokens[0] == "potential_mode") {
    force_.parse_potential_mode(tokens);
  } else if (tokens[0] == "minimize") {
    force_.check_potential_mode();
    Minimize minimize;
    minimize.parse_minimize(
      tokens,
      integrate_.get_fixed_group(),
      integrate_.get_fixed_grouping_method(),
      force_,
      box_,
      atom_,
      group_);
  } else if (tokens[0] == "compute_phonon") {
    force_.check_potential_mode();
    Hessian hessian;
    hessian.parse(tokens);
    if (!has_replicate_) {
      PRINT_INPUT_ERROR("replicate keyword not found in run.in file.");
    }
    hessian.compute(force_, box_, atom_, group_, replicate_size_);
  } else if (tokens[0] == "compute_hessian") {
    force_.check_potential_mode();
    NEP_Hessian_Command hessian;
    hessian.parse(tokens);
    hessian.compute(force_, box_, atom_, first_potential_filename_, run_input);
  } else if (tokens[0] == "compute_cohesive") {
    force_.check_potential_mode();
    Cohesive cohesive;
    cohesive.parse(tokens, 0);
    cohesive.compute(box_, atom_, group_, force_);
  } else if (tokens[0] == "compute_elastic") {
    force_.check_potential_mode();
    Cohesive cohesive;
    cohesive.parse(tokens, 1);
    cohesive.compute(box_, atom_, group_, force_);
  } else if (tokens[0] == "change_box") {
    parse_change_box(tokens);
  } else if (tokens[0] == "velocity_ramp") {
    parse_velocity_ramp(tokens);
  } else if (tokens[0] == "ensemble") {
    integrate_.parse_ensemble(tokens, atom_, box_, group_, run_input);
  } else if (tokens[0] == "time_step") {
    parse_time_step(tokens);
  } else if (tokens[0] == "correct_velocity") {
    parse_correct_velocity(tokens, group_);
  } else if (tokens[0] == "fix") {
    integrate_.parse_fix(tokens, group_);
  } else if (tokens[0] == "move") {
    integrate_.parse_move(tokens, group_);
  } else if (tokens[0] == "kspace") {
    if (has_seen_kspace_command_) {
      PRINT_INPUT_ERROR("kspace can only appear once.");
    }
    has_seen_kspace_command_ = true;
  } else if (tokens[0] == "dftd3") {
    if (has_seen_dftd3_command_) {
      PRINT_INPUT_ERROR("dftd3 can only appear once.");
    }
    has_seen_dftd3_command_ = true;
  } else if (tokens[0] == "run") {
    force_.check_potential_mode();
    parse_run(tokens);
  } else if (!measure_.parse_action(
               tokens, integrate_, group_, atom_, box_, first_potential_filename_, run_input)) {
    PRINT_KEYWORD_ERROR(tokens[0].c_str());
  }
}

void Run::parse_velocity_ramp(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 7 && num_param != 10) {
    PRINT_INPUT_ERROR("velocity_ramp should have 6 or 9 parameters.");
  }

  const int vdim = tokens[1] == "vx" ? 0 : tokens[1] == "vy" ? 1 : tokens[1] == "vz" ? 2 : -1;
  if (vdim < 0) {
    PRINT_INPUT_ERROR("velocity_ramp velocity component should be vx, vy, or vz.");
  }
  const int dim = tokens[4] == "x" ? 0 : tokens[4] == "y" ? 1 : tokens[4] == "z" ? 2 : -1;
  if (dim < 0) {
    PRINT_INPUT_ERROR("velocity_ramp coordinate direction should be x, y, or z.");
  }

  double vlo, vhi, clo, chi;
  if (
    !is_valid_real(tokens[2], &vlo) || !is_valid_real(tokens[3], &vhi) ||
    !std::isfinite(vlo * TIME_UNIT_CONVERSION) || !std::isfinite(vhi * TIME_UNIT_CONVERSION)) {
    PRINT_INPUT_ERROR("velocity_ramp endpoint velocities should be finite real numbers.");
  }
  if (
    !is_valid_real(tokens[5], &clo) || !is_valid_real(tokens[6], &chi) ||
    !std::isfinite(chi - clo) || chi <= clo) {
    PRINT_INPUT_ERROR("velocity_ramp requires finite coordinates with chi > clo and finite width.");
  }

  int group_label = -1;
  int grouping_method = -1;
  if (num_param == 10) {
    if (tokens[7] != "group") {
      PRINT_INPUT_ERROR("velocity_ramp optional arguments should start with group.");
    }
    if (
      !is_valid_int(tokens[8], &grouping_method) || grouping_method < 0 ||
      grouping_method >= static_cast<int>(group_.size())) {
      PRINT_INPUT_ERROR("velocity_ramp grouping method is out of range.");
    }
    if (
      !is_valid_int(tokens[9], &group_label) || group_label < 0 ||
      group_label >= group_[grouping_method].number) {
      PRINT_INPUT_ERROR("velocity_ramp group label is out of range.");
    }
  }

  printf("Add a linear velocity ramp once.\n");
  printf("    %s from %g to %g A/fs.\n", tokens[1].c_str(), vlo, vhi);
  printf("    %s from %g to %g A.\n", tokens[4].c_str(), clo, chi);
  if (grouping_method >= 0) {
    printf("    for group %d in grouping method %d.\n", group_label, grouping_method);
  } else {
    printf("    for the whole system.\n");
  }

  vlo *= TIME_UNIT_CONVERSION;
  vhi *= TIME_UNIT_CONVERSION;
  velocity_.apply_ramp(
    vdim, vlo, vhi, dim, clo, chi, grouping_method, group_label, group_, make_atom_range(atom_));
}

void Run::parse_correct_velocity(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  printf("Correct linear and angular momenta.\n");

  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("correct_velocity should have 1 or 2 parameters.\n");
  }
  if (!is_valid_int(tokens[1], &velocity_.velocity_correction_interval)) {
    PRINT_INPUT_ERROR("velocity correction interval should be an integer.\n");
  }
  if (velocity_.velocity_correction_interval < 10) {
    PRINT_INPUT_ERROR("velocity correction interval should >= 10.\n");
  }

  printf("    every %d steps.\n", velocity_.velocity_correction_interval);

  if (num_param == 3) {
    if (!is_valid_int(tokens[2], &velocity_.velocity_correction_group_method)) {
      PRINT_INPUT_ERROR("velocity correction group method should be an integer.\n");
    }
    if (velocity_.velocity_correction_group_method < 0) {
      PRINT_INPUT_ERROR("grouping method should >= 0.\n");
    }
    if (static_cast<size_t>(velocity_.velocity_correction_group_method) >= group.size()) {
      PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
    }
  }

  if (velocity_.velocity_correction_group_method < 0) {
    printf("    for the whole system.\n");
  } else {
    printf(
      "    for individual groups in group method %d.\n",
      velocity_.velocity_correction_group_method);
  }

  velocity_.do_velocity_correction = true;
}

void Run::parse_time_step(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("time_step should have 1 or 2 parameters.\n");
  }
  if (!is_valid_real(tokens[1], &time_step_)) {
    PRINT_INPUT_ERROR("time_step should be a real number.\n");
  }
  printf("Time step for this run is %g fs.\n", time_step_);
  time_step_ /= TIME_UNIT_CONVERSION;
  max_distance_per_step_ = 0.0;
  if (num_param == 3) {
    if (!is_valid_real(tokens[2], &max_distance_per_step_)) {
      PRINT_INPUT_ERROR("max distance per step should be a real number.\n");
    }
    if (max_distance_per_step_ <= 0.0) {
      PRINT_INPUT_ERROR("max distance per step should > 0.\n");
    }
    printf("    max distance per step = %g A.\n", max_distance_per_step_);
  }
}

void Run::parse_run(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  int number_of_steps;
  if (num_param != 2) {
    PRINT_INPUT_ERROR("run should have 1 parameter.\n");
  }
  if (!is_valid_int(tokens[1], &number_of_steps)) {
    PRINT_INPUT_ERROR("number of steps should be an integer.\n");
  }
  if (number_of_steps <= 0) {
    PRINT_INPUT_ERROR("number of steps should be positive.\n");
  }
  if (!integrate_.has_ensemble()) {
    PRINT_INPUT_ERROR("An ensemble must be specified before each run.");
  }
  printf("Run %d steps.\n", number_of_steps);

  // set target temperature for temperature-dependent NEP
  force_.set_temperature_range(
    integrate_.get_temperature1(), integrate_.get_temperature2(), number_of_steps);

  // In MDI mode the driver controls stepping, so record the requested run
  // length but do not execute the run here.
  if (skip_run_commands_) {
    mdi_number_of_steps_ = number_of_steps;
    printf("  (skipping run execution in MDI mode)\n");
    return;
  }

  perform_a_run(number_of_steps);
}

void Run::parse_change_box(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 4 && num_param != 7) {
    PRINT_INPUT_ERROR("change_box can only have 1 or 3 or 6 parameters\n.");
  }

  if (atom_.number_of_beads > 0) {
    PRINT_INPUT_ERROR("change_box is not supported while PIMD bead coordinates exist.");
  }

  double deformation_matrix[3][3] = {0.0};

  if (!is_valid_real(tokens[1], &deformation_matrix[0][0])) {
    PRINT_INPUT_ERROR("box change parameter in xx should be a number.");
  }
  deformation_matrix[1][1] = deformation_matrix[2][2] = deformation_matrix[0][0];

  if (num_param >= 4) {
    if (!is_valid_real(tokens[2], &deformation_matrix[1][1])) {
      PRINT_INPUT_ERROR("box change parameter in yy should be a number.");
    }
    if (!is_valid_real(tokens[3], &deformation_matrix[2][2])) {
      PRINT_INPUT_ERROR("box change parameter in zz should be a number.");
    }
  }

  if (num_param == 7) {
    if (!is_valid_real(tokens[4], &deformation_matrix[1][2])) {
      PRINT_INPUT_ERROR("box change parameter in yz should be a number.");
    }
    if (!is_valid_real(tokens[5], &deformation_matrix[0][2])) {
      PRINT_INPUT_ERROR("box change parameter in xz should be a number.");
    }
    if (!is_valid_real(tokens[6], &deformation_matrix[0][1])) {
      PRINT_INPUT_ERROR("box change parameter in xy should be a number.");
    }
    deformation_matrix[1][0] = deformation_matrix[0][1];
    deformation_matrix[2][0] = deformation_matrix[0][2];
    deformation_matrix[2][1] = deformation_matrix[1][2];
  }

  printf("Change box:\n");
  printf("    in xx by %g A.\n", deformation_matrix[0][0]);
  printf("    in yy by %g A.\n", deformation_matrix[1][1]);
  printf("    in zz by %g A.\n", deformation_matrix[2][2]);
  printf("    in yz and zy by strain %g.\n", deformation_matrix[1][2]);
  printf("    in xz and zx by strain %g.\n", deformation_matrix[0][2]);
  printf("    in xy and yx by strain %g.\n", deformation_matrix[0][1]);

  for (int d = 0; d < 3; ++d) {
    const double delta = deformation_matrix[d][d];
    const double diagonal = box_.cpu_h[d * 3 + d];
    if (delta == 0.0) {
      deformation_matrix[d][d] = 1.0;
    } else {
      if (diagonal == 0.0) {
        PRINT_INPUT_ERROR(
          "change_box cannot apply a nonzero increment to a zero diagonal box component.");
      }
      deformation_matrix[d][d] = (diagonal + delta) / diagonal;
      if (!std::isfinite(deformation_matrix[d][d])) {
        PRINT_INPUT_ERROR("change_box deformation matrix must be finite.");
      }
    }
  }

  printf("    Deformation matrix =\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", deformation_matrix[d1][d2]);
    }
    printf("\n");
  }

  printf("    Original box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box_.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }

  Box new_box = box_;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double tmp = 0.0;
      for (int k = 0; k < 3; ++k) {
        tmp += deformation_matrix[r][k] * box_.cpu_h[k * 3 + c];
      }
      new_box.cpu_h[r * 3 + c] = tmp;
    }
  }
  const double volume = new_box.get_volume();
  if (!std::isfinite(volume) || volume == 0.0) {
    PRINT_INPUT_ERROR("change_box cell volume must be finite and nonzero.");
  }
  new_box.get_inverse();
  for (int n = 9; n < 18; ++n) {
    if (!std::isfinite(new_box.cpu_h[n])) {
      PRINT_INPUT_ERROR("change_box inverse cell matrix must be finite.");
    }
  }
  box_ = new_box;

  deform_atoms(make_atom_range(atom_), deformation_matrix);

  printf("    Changed box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box_.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }
}

// -----------------------------------------------------------------------------
// MDI helper implementations
// -----------------------------------------------------------------------------

int Run::mdi_get_natoms() { return atom_.number_of_atoms; }

void Run::mdi_get_positions(std::vector<double>& out_positions)
{
  const int N = atom_.number_of_atoms;
  out_positions.resize(N * 3);
  atom_.position_per_atom.copy_to_host(out_positions.data());
}

void Run::mdi_set_positions(const double* positions)
{
  const int N = atom_.number_of_atoms;
  atom_.position_per_atom.copy_from_host(positions, (size_t)(N * 3));
  atom_.update_unwrapped_position(box_);
}

void Run::mdi_compute_forces()
{
  compute_force();
}

void Run::mdi_get_forces(std::vector<double>& out_forces)
{
  const int N = atom_.number_of_atoms;
  out_forces.resize(N * 3);
  atom_.force_per_atom.copy_to_host(out_forces.data());
}

void Run::mdi_get_potential(std::vector<double>& out_potential)
{
  const int N = atom_.number_of_atoms;
  out_potential.resize(N);
  atom_.potential_per_atom.copy_to_host(out_potential.data());
}

void Run::mdi_set_forces(const double* forces)
{
  // Set external forces from a QM code (e.g. VASP) into GPUMD.
  const int N = atom_.number_of_atoms;
  atom_.force_per_atom.copy_from_host(forces, (size_t)(N * 3));
  // mark that external forces should be used for the next integrate step
  external_forces_pending_ = true;
  printf("[MDI] Forces set from external QM calculation (external_forces_pending=1)\n");
}

void Run::mdi_set_energy(double energy)
{
  external_total_energy_ = energy;
  external_energy_pending_ = true;
}

void Run::mdi_set_stress(const double* stress_3x3)
{
  for (int i = 0; i < 9; ++i) {
    external_stress_[i] = stress_3x3[i];
  }
  external_stress_pending_ = true;
}

void Run::mdi_initialize_for_mdi()
{
  // Prepare the integrator/measure actions for single-step operation. This
  // mirrors the setup done at the beginning of perform_a_run().
  const int requested_steps = (mdi_number_of_steps_ > 0) ? mdi_number_of_steps_ : 1;
  const bool adaptive_time_step = max_distance_per_step_ > 0.0;
  const auto type = integrate_.get_type();
  if (
    adaptive_time_step && (type == EnsembleType::MTTK || type == EnsembleType::NPT_QTB ||
                           type == EnsembleType::NPHUG || type == EnsembleType::MSST)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by MTTK, NPT-QTB, NPHug, or MSST.");
  }
  if (
    adaptive_time_step &&
    (type == EnsembleType::NVT_QTB || type == EnsembleType::TI_AS || type == EnsembleType::TI_RS)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by NVT-QTB, TI_AS, or TI_RS.");
  }
  force_.request_neighbors(integrate_.neighbor_cutoff());
  integrate_.initialize(time_step_, atom_, box_, group_);
  measure_.pre_run(
    requested_steps, time_step_, adaptive_time_step, integrate_, group_, atom_, box_, force_);

  const auto atoms = make_atom_range(atom_);
  compute_force();
  atoms.update_unwrapped_position(box_);
  measure_.setup_force(time_step_, integrate_, group_, atom_, box_, force_);
  if (adaptive_time_step && max_v2_.empty()) {
    max_v2_.resize(atoms.size());
    for (auto local_atoms : atoms)
      max_v2_[local_atoms.index].resize(1);
  }
  mdi_step_counter_ = 0;
  mdi_initial_time_step_ = time_step_;
}

void Run::mdi_finalize_for_mdi()
{
  // Mirror the teardown done at the end of perform_a_run().
  const int requested_steps = (mdi_number_of_steps_ > 0) ? mdi_number_of_steps_ : 1;
  measure_.finish_output();
  if (gpu_error_check()) {
    CHECK(gpuStreamSynchronize(nullptr));
    check_gpu_errors();
  }
  measure_.post_run(requested_steps, time_step_, integrate_, atom_, box_);
  force_.request_neighbors(0.0);
  integrate_.finalize(atom_, box_);
  velocity_.finalize();
  max_distance_per_step_ = 0.0;
}

void Run::mdi_step_one()
{
  // Perform a single integration step similar to one iteration of
  // perform_a_run(), so that dump_* / compute_* keywords keep working in MDI
  // mode. When forces were supplied by the driver (mdi_set_forces), the
  // internal potential is skipped for that step.
  //
  // The MDI driver controls how many steps are taken, so we advance the step
  // counter monotonically (proper thermostat-chain indexing and a one-time
  // first-step initialization) and keep the temperature-ramp denominator at
  // the requested run length; once the driver goes past it, the denominator
  // tracks the step so the ratio saturates at 1 instead of growing unbounded.
  const int requested_steps = (mdi_number_of_steps_ > 0) ? mdi_number_of_steps_ : 1;
  const int ramp_steps =
    (mdi_step_counter_ < requested_steps) ? requested_steps : mdi_step_counter_ + 1;

  const auto atoms = make_atom_range(atom_);
  measure_.plan(mdi_step_counter_);
  velocity_.correct_velocity(mdi_step_counter_, group_, atoms);

  if (max_distance_per_step_ > 0.0) {
    time_step_ = calculate_time_step(
      atoms, max_distance_per_step_, mdi_initial_time_step_, max_v2_.data());
  }
  global_time_ += time_step_;

  integrate_.compute1(time_step_, mdi_step_counter_, ramp_steps, group_, box_, atom_, thermo_);
  measure_.post_integrate1(mdi_step_counter_, time_step_, integrate_, group_, atom_, box_, force_);

  force_.advance_temperature();

  measure_.pre_force(
    requested_steps, mdi_step_counter_, time_step_, integrate_, group_, atom_, box_, force_);
  if (!external_forces_pending_) {
    compute_force();
  } else {
    printf("[MDI] Using external forces for integration\n");
  }

  // Apply optional external energy/stress so GPUMD thermo/dump outputs remain consistent.
  if (external_energy_pending_) {
    const int N = atom_.number_of_atoms;
    std::vector<double> potential_per_atom(N, external_total_energy_ / std::max(1, N));
    atom_.potential_per_atom.copy_from_host(potential_per_atom.data(), N);
    external_energy_pending_ = false;
  }
  if (external_stress_pending_) {
    const int N = atom_.number_of_atoms;
    std::vector<double> virial_per_atom(N * 9, 0.0);
    const double volume = box_.get_volume();
    const double per_atom = 1.0 / std::max(1, N);
    // GPUMD uses virial convention with stress = -virial / V.
    const double W_xx = -external_stress_[0] * volume * per_atom;
    const double W_yy = -external_stress_[4] * volume * per_atom;
    const double W_zz = -external_stress_[8] * volume * per_atom;
    const double W_xy = -external_stress_[1] * volume * per_atom;
    const double W_xz = -external_stress_[2] * volume * per_atom;
    const double W_yz = -external_stress_[5] * volume * per_atom;
    for (int i = 0; i < N; ++i) {
      virial_per_atom[i] = W_xx;
      virial_per_atom[N + i] = W_yy;
      virial_per_atom[2 * N + i] = W_zz;
      virial_per_atom[3 * N + i] = W_xy;
      virial_per_atom[4 * N + i] = W_xz;
      virial_per_atom[5 * N + i] = W_yz;
      // keep full tensor symmetric for dump formats that use 9 components
      virial_per_atom[6 * N + i] = W_xy;
      virial_per_atom[7 * N + i] = W_xz;
      virial_per_atom[8 * N + i] = W_yz;
    }
    atom_.virial_per_atom.copy_from_host(virial_per_atom.data(), N * 9);
    external_stress_pending_ = false;
  }

  atoms.update_unwrapped_position(box_);
  measure_.post_force(mdi_step_counter_, time_step_, integrate_, group_, atom_, box_, force_);

  integrate_.compute2(
    time_step_, mdi_step_counter_, ramp_steps, group_, box_, atom_, thermo_, force_);
  atoms.update_unwrapped_position(box_);

  // Keep measure behavior consistent with normal runs (important for dump_* outputs).
  measure_.end_of_step(
    requested_steps,
    mdi_step_counter_,
    global_time_,
    integrate_,
    group_,
    atom_,
    box_,
    thermo_,
    force_);

  mdi_step_counter_++;
  // clear external forces flag after integration
  external_forces_pending_ = false;
}

static void check_initialization_order(const RunInput& run_input)
{
  bool has_velocity = false;
  bool velocity_closed = false;
  bool potential_closed = false;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.empty())
      continue;
    const auto& key = line.tokens[0];
    if (key == "run" || key == "minimize") {
      velocity_closed = true;
      potential_closed = true;
    } else if (
      key == "change_box" || key == "velocity_ramp" || key == "correct_velocity" ||
      key == "add_random_force" || key == "ensemble") {
      velocity_closed = true;
    } else if (key == "velocity") {
      if (has_velocity)
        PRINT_INPUT_ERROR("velocity can only appear once.");
      if (velocity_closed)
        PRINT_INPUT_ERROR(("run.in line " + std::to_string(line.line_number) +
                           ": velocity must appear before velocity_ramp, correct_velocity, "
                           "change_box, add_random_force, minimize, ensemble or run.")
                            .c_str());
      has_velocity = true;
    } else if (key == "potential" && potential_closed) {
      PRINT_INPUT_ERROR(("run.in line " + std::to_string(line.line_number) +
                         ": all potential commands must appear before the first minimize or run.")
                          .c_str());
    }
  }
}

void run_subrun(const RunInput& run_input) { Run run(run_input); }

void run_gpumd(const RunInput& run_input) { run_subrun(run_input); }
