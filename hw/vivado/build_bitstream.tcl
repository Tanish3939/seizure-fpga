# Synthesis, implementation and the overlay files (SPEC.md, Task 8.2; decisions D83). It
# runs after build_bd.tcl, from hw/build/:
#
#   cd hw/build && vivado -mode batch -nojournal -log build_bitstream.log \
#       -source ../vivado/build_bitstream.tcl
#
# Synthesis and implementation run with 4 jobs and the default strategies. The config's
# hw.impl_strategy can name Performance_Explore, the spec's second timing contingency.
# It writes to hw/build/out/:
#
#   seizure_accel.bit, seizure_accel.hwh   the overlay, with the shared basename of H7
#   reports/utilization.rpt, reports/timing_summary.rpt, reports/power.rpt
#
# `make bitstream` copies the overlay to hw/build/ only after hw/scripts/check_impl.py
# passes, so a bitstream that misses timing never sits where Phase 9's deploy looks.
#
# Tcl 8.5 only: Vivado's interpreter. tests/hw/test_vivado_tcl.py runs this script under
# tclsh with stand-ins for the Vivado commands.

proc fail {message} {
    puts stderr "build_bitstream.tcl: $message"
    exit 2
}

proc env_or {name fallback} {
    if {[info exists ::env($name)] && [string trim $::env($name)] ne ""} {
        return [string trim $::env($name)]
    }
    return $fallback
}

set root [file normalize [env_or VIVADO_ROOT [file join [file dirname [info script]] .. ..]]]
if {[regexp {\s} $root]} {
    fail "the repository path \"$root\" contains whitespace, which Vivado's generated\
        scripts do not quote: clone the repository to a path without spaces"
}
set params_tcl [file join $root hw build vivado_params.tcl]
if {![file isfile $params_tcl]} {
    fail "no $params_tcl: run make hls-params first"
}
source $params_tcl ;# VIVADO_PART, VIVADO_BOARD, VIVADO_FCLK_MHZ, VIVADO_IMPL_STRATEGY

set proj_name seizure_accel
set bd_name seizure_bd
set proj_dir [file join $root hw build vivado]
set proj_file [file join $proj_dir $proj_name.xpr]
set out_dir [file join $root hw build out]
set reports_dir [file join $out_dir reports]
set jobs 4
if {![file isfile $proj_file]} {
    fail "no $proj_file: run build_bd.tcl first"
}

# Launch a run, wait for it and stop unless it completed.
proc run_to_end {run args} {
    launch_runs $run {*}$args -jobs $::jobs
    wait_on_run $run
    set status [get_property STATUS [get_runs $run]]
    if {[get_property PROGRESS [get_runs $run]] ne "100%" || ![string match "*Complete*" $status]} {
        fail "$run did not complete ($status): see\
            [file join [get_property DIRECTORY [get_runs $run]] runme.log]"
    }
    puts "build_bitstream.tcl: $run: $status"
}

open_project $proj_file
set_property strategy $VIVADO_IMPL_STRATEGY [get_runs impl_1]
reset_run synth_1
run_to_end synth_1
run_to_end impl_1 -to_step write_bitstream

open_run impl_1
file mkdir $reports_dir
report_utilization -file [file join $reports_dir utilization.rpt]
report_timing_summary -max_paths 10 -file [file join $reports_dir timing_summary.rpt]
report_power -file [file join $reports_dir power.rpt]

set top [get_property top [current_fileset]]
set bit [file join [get_property DIRECTORY [get_runs impl_1]] $top.bit]
if {![file isfile $bit]} {
    fail "implementation left no $bit"
}
# The hardware handoff: in <project>.gen since Vivado 2020.1, in <project>.srcs before.
set hwh ""
foreach generated [list $proj_name.gen $proj_name.srcs] {
    set candidate [file join $proj_dir $generated sources_1 bd $bd_name hw_handoff $bd_name.hwh]
    if {[file isfile $candidate]} {
        set hwh $candidate
        break
    }
}
if {$hwh eq ""} {
    fail "no $bd_name.hwh under $proj_dir"
}
file copy -force $bit [file join $out_dir seizure_accel.bit]
file copy -force $hwh [file join $out_dir seizure_accel.hwh]

set info [open [file join $reports_dir build_info.txt] a]
puts $info "impl_strategy: $VIVADO_IMPL_STRATEGY"
puts $info "jobs: $jobs"
close $info
close_project
puts "build_bitstream.tcl: wrote [file join $out_dir seizure_accel.bit] and seizure_accel.hwh"
exit 0
