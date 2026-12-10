# Vitis HLS flow for the seizure_accel IP (SPEC.md, Task 7.9). The Makefile runs it from
# hw/build/ (so the tool's logs land there), one or more steps per call:
#
#   make hls-csim   ->  HLS_STEPS=csim    HLS_SETS="vectors/sample vectors/chb06 ..."
#   make hls-cosim  ->  HLS_STEPS=synth, then the budget check, then HLS_STEPS=cosim
#   make ip         ->  HLS_STEPS=synth (if the sources changed), then HLS_STEPS=export
#
# By hand, from the repository root (vector sets relative to it or absolute):
#
#   cd hw/build && HLS_STEPS="synth cosim" HLS_SETS=vectors/sample vitis_hls -f ../hls/run_hls.tcl
#
# Steps, in the order given:
#   csim    C simulation of the test bench on HLS_SETS, in hw/build/hls_csim, a project of
#           its own, so that it never discards the synthesized solution (decisions D78)
#   synth   a fresh hw/build/hls project and csynth_design; reports in solution1/syn/report
#   cosim   C/RTL co-simulation (Verilog) of the synthesized solution on HLS_SETS
#   export  export_design -format ip_catalog, copied to hw/build/ip/ (component.xml there)
#
# The part and clock come from hw/build/hls_params.tcl, which hw/scripts/gen_params.py
# writes from the config (make hls-params). The 12.5 % clock uncertainty is the spec's.

proc fail {message} {
    puts stderr "run_hls.tcl: $message"
    exit 2
}

proc env_or {name fallback} {
    if {[info exists ::env($name)] && [string trim $::env($name)] ne ""} {
        return [string trim $::env($name)]
    }
    return $fallback
}

# The repository root: HLS_ROOT from the Makefile, else two levels above this script.
set root [file normalize [env_or HLS_ROOT [file join [file dirname [info script]] .. ..]]]
if {[regexp {\s} $root]} {
    fail "the repository path \"$root\" contains whitespace, which the Vitis HLS build\
        scripts do not quote: clone the repository to a path without spaces"
}
set params_tcl [file join $root hw build hls_params.tcl]
if {![file isfile $params_tcl]} {
    fail "no $params_tcl: run make hls-params first"
}
source $params_tcl ;# HLS_PART, HLS_CLOCK_NS

set include_dir [file join $root hw hls include]
set cflags "-std=c++14 -I$include_dir"
set sources {}
foreach f {seizure_accel.cpp loader.cpp filter.cpp cnn.cpp} {
    lappend sources [file join $root hw hls src $f]
}
set testbench [file join $root hw hls tb tb_seizure_accel.cpp]
set synth_project [file join $root hw build hls]
set csim_project [file join $root hw build hls_csim]
set ip_dir [file join $root hw build ip]

# The test bench's arguments: absolute paths of the vector sets, since the simulations run
# inside the project directory.
proc vector_sets {} {
    global root
    set dirs {}
    foreach s [env_or HLS_SETS vectors/sample] {
        set d [file normalize [file join $root $s]]
        if {![file isfile [file join $d meta.json]]} {
            fail "no vector set at $d (only vectors/sample is in git; copy the rest)"
        }
        lappend dirs $d
    }
    return [join $dirs " "]
}

# A new project with its one solution, discarding any earlier one at that path.
proc new_project {dir} {
    global sources testbench cflags HLS_PART HLS_CLOCK_NS
    open_project -reset $dir
    set_top seizure_accel
    foreach f $sources {
        add_files -cflags $cflags $f
    }
    add_files -tb -cflags $cflags $testbench
    open_solution -reset -flow_target vivado solution1
    set_part $HLS_PART
    create_clock -period $HLS_CLOCK_NS -name default
    set_clock_uncertainty 12.5%
    config_export -format ip_catalog -rtl verilog
}

# The project that the synth step left.
proc open_synthesized {} {
    global synth_project
    if {![file isfile [file join $synth_project solution1 syn report csynth.xml]]} {
        fail "no synthesized solution in $synth_project: run the synth step first"
    }
    open_project $synth_project
    open_solution solution1
}

set steps [env_or HLS_STEPS csim]
foreach step $steps {
    if {[lsearch -exact {csim synth cosim export} $step] < 0} {
        fail "unknown step \"$step\" in HLS_STEPS: use csim, synth, cosim or export"
    }
}
# Check the vector sets before any step, so a missing one fails before synthesis.
if {[lsearch -exact $steps csim] >= 0 || [lsearch -exact $steps cosim] >= 0} {
    set tb_argv [vector_sets]
}
foreach step $steps {
    puts "run_hls.tcl: $step"
    switch -- $step {
        csim {
            new_project $csim_project
            csim_design -O -argv $tb_argv
        }
        synth {
            new_project $synth_project
            csynth_design
        }
        cosim {
            open_synthesized
            cosim_design -O -rtl verilog -argv $tb_argv
        }
        export {
            open_synthesized
            export_design -format ip_catalog
            set exported [file join $synth_project solution1 impl ip]
            if {![file isfile [file join $exported component.xml]]} {
                fail "export_design left no $exported/component.xml"
            }
            file delete -force $ip_dir
            file copy $exported $ip_dir
            puts "run_hls.tcl: IP exported to $ip_dir"
        }
    }
    close_project
}
exit 0
