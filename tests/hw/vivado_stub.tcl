# Stand-ins for the Vivado commands that hw/vivado/build_bd.tcl and build_bitstream.tcl call,
# for tests/hw/test_vivado_tcl.py (decisions D82, D83). Usage:
#
#   tclsh vivado_stub.tcl SCRIPT LOG
#
# It sources SCRIPT and logs to LOG one record per line, fields separated by tabs:
#
#   CALL <command> <arg>...         every command that changes something, as called
#   PROP <object> <key> <value>     each property that set_property sets
#   CELL <name> <ip or module>      create_bd_cell
#   NET <pin> <pin>...              connect_bd_net
#   INTF <pin> <pin>                connect_bd_intf_net
#   PINS <cell> <pin>...            at exit, each cell's pins as modelled below
#   INTFS <cell> <interface>...     at exit, each cell's interface pins
#   EXIT <status>                   the status the script exited with
#
# The cells are modelled as closely as the tests need. A pin that the IP would not have,
# given its properties (an interconnect's ports, a disabled PS interface), makes
# get_bd_pins return nothing, as Vivado does. The model comes from Vivado 2023.1's IP, so
# it checks what the scripts ask of Vivado, not Vivado itself.
#
# Environment: STUB_BOARD_PARTS, the board parts Vivado finds; STUB_FAIL_RUN, a run that
# fails; STUB_VERSION, Vivado's version (default 2023.1). Tcl 8.5, like Vivado.

set stub_script [lindex $argv 0]
set stub_log [open [lindex $argv 1] w]
fconfigure $stub_log -buffering line

proc record {kind args} {
    puts $::stub_log [join [concat [list $kind] $args] "\t"]
}

proc stub_env {name {fallback ""}} {
    if {[info exists ::env($name)]} {
        return $::env($name)
    }
    return $fallback
}

# Options of the form -name value, and flags, before the positional arguments.
proc stub_options {argv flags} {
    set options {}
    set rest {}
    for {set i 0} {$i < [llength $argv]} {incr i} {
        set a [lindex $argv $i]
        if {[lsearch -exact $flags $a] >= 0} {
            dict set options $a 1
        } elseif {[string match -* $a] && $i + 1 < [llength $argv]} {
            dict set options $a [lindex $argv [incr i]]
        } else {
            lappend rest $a
        }
    }
    return [list $options $rest]
}

set stub_catalog {
    xilinx.com:ip:processing_system7:5.5
    xilinx.com:ip:axi_dma:7.1
    xilinx.com:ip:axi_interconnect:2.1
    xilinx.com:ip:smartconnect:1.0
    xilinx.com:ip:xlconcat:2.1
    xilinx.com:ip:proc_sys_reset:5.0
}
array set stub_cells {}
array set stub_prop {}
set stub_files {}
set stub_project_dir ""
set stub_project_name ""

# The stand-in .xpr is a Tcl script that restores the project's state when opened.
proc stub_persist {line} {
    if {$::stub_project_dir eq ""} {
        return
    }
    set out [open [file join $::stub_project_dir $::stub_project_name.xpr] a]
    puts $out $line
    close $out
}

proc stub_get {object key fallback} {
    if {[info exists ::stub_prop($object,$key)]} {
        return $::stub_prop($object,$key)
    }
    return $fallback
}

# Numbered AXI ports of an interconnect: S00_AXI..., with clock and reset pins if asked.
proc stub_ports {prefix count clocks} {
    set intfs {}
    set pins {}
    for {set i 0} {$i < $count} {incr i} {
        set port [format %s%02d $prefix $i]
        lappend intfs ${port}_AXI
        if {$clocks} {
            lappend pins ${port}_ACLK ${port}_ARESETN
        }
    }
    return [list $pins $intfs]
}

# The pins or interface pins (kind: pins or intfs) of a cell, given its properties.
proc cell_pins {cell kind} {
    set object /$cell
    set pins {}
    set intfs {}
    switch -- $::stub_cells($cell) {
        processing_system7 {
            set pins {FCLK_CLK0 FCLK_RESET0_N}
            set intfs {DDR FIXED_IO}
            if {[stub_get $object CONFIG.PCW_USE_M_AXI_GP0 0]} {
                lappend pins M_AXI_GP0_ACLK
                lappend intfs M_AXI_GP0
            }
            if {[stub_get $object CONFIG.PCW_USE_S_AXI_HP0 0]} {
                lappend pins S_AXI_HP0_ACLK
                lappend intfs S_AXI_HP0
            }
            if {[stub_get $object CONFIG.PCW_USE_FABRIC_INTERRUPT 0]
                    && [stub_get $object CONFIG.PCW_IRQ_F2P_INTR 0]} {
                lappend pins IRQ_F2P
            }
        }
        axi_dma {
            set pins {s_axi_lite_aclk axi_resetn}
            set intfs {S_AXI_LITE}
            if {[stub_get $object CONFIG.c_include_sg 1]} {
                lappend pins m_axi_sg_aclk
                lappend intfs M_AXI_SG
            }
            if {[stub_get $object CONFIG.c_include_mm2s 1]} {
                lappend pins m_axi_mm2s_aclk mm2s_introut
                lappend intfs M_AXI_MM2S M_AXIS_MM2S
            }
            if {[stub_get $object CONFIG.c_include_s2mm 1]} {
                lappend pins m_axi_s2mm_aclk s2mm_introut
                lappend intfs M_AXI_S2MM S_AXIS_S2MM
            }
        }
        axi_interconnect {
            set pins {ACLK ARESETN}
            foreach {prefix key} {S CONFIG.NUM_SI M CONFIG.NUM_MI} {
                lassign [stub_ports $prefix [stub_get $object $key 1] 1] p i
                set pins [concat $pins $p]
                set intfs [concat $intfs $i]
            }
        }
        smartconnect {
            set pins {aclk aresetn}
            foreach {prefix key} {S CONFIG.NUM_SI M CONFIG.NUM_MI} {
                lassign [stub_ports $prefix [stub_get $object $key 1] 0] p i
                set intfs [concat $intfs $i]
            }
        }
        xlconcat {
            set pins {dout}
            for {set i 0} {$i < [stub_get $object CONFIG.NUM_PORTS 2]} {incr i} {
                lappend pins In$i
            }
        }
        proc_sys_reset {
            set pins {slowest_sync_clk ext_reset_in aux_reset_in mb_debug_sys_rst dcm_locked
                mb_reset bus_struct_reset peripheral_reset interconnect_aresetn
                peripheral_aresetn}
        }
        seizure_accel {
            set pins {ap_clk ap_rst_n interrupt timestamp}
            set intfs {s_axi_control s_in s_out}
        }
        cycle_counter {
            set pins {clk rst_n count}
        }
        default {
            error "stub: no pin model for $::stub_cells($cell)"
        }
    }
    return [set $kind]
}

proc stub_pin {path kind} {
    set parts [split [string trimleft $path /] /]
    if {[llength $parts] != 2} {
        return ""
    }
    lassign $parts cell name
    if {![info exists ::stub_cells($cell)]} {
        return ""
    }
    if {[lsearch -exact [cell_pins $cell $kind] $name] < 0} {
        return ""
    }
    return /$cell/$name
}

# --- Tool and project --------------------------------------------------------------------

proc version {args} {
    return [stub_env STUB_VERSION 2023.1]
}

proc set_param {args} {
    record CALL set_param {*}$args
}

proc create_project {args} {
    record CALL create_project {*}$args
    lassign [stub_options $args {-force}] options rest
    lassign $rest name dir
    file mkdir $dir
    close [open [file join $dir $name.xpr] w]
    set ::stub_project_dir $dir
    set ::stub_project_name $name
    return $name
}

proc open_project {path} {
    record CALL open_project $path
    if {![file isfile $path]} {
        error "stub: no project $path"
    }
    set ::stub_project_dir [file dirname $path]
    set ::stub_project_name [file rootname [file tail $path]]
    source $path
    return $::stub_project_name
}

proc close_project {args} {
    record CALL close_project {*}$args
}

proc current_project {args} {
    return $::stub_project_name
}

proc current_fileset {args} {
    return sources_1
}

proc get_board_parts {args} {
    set found {}
    foreach part [stub_env STUB_BOARD_PARTS] {
        if {[string match [lindex $args end] $part]} {
            lappend found $part
        }
    }
    return $found
}

proc set_property {args} {
    record CALL set_property {*}$args
    if {[lindex $args 0] eq "-dict"} {
        lassign $args _ pairs objects
    } else {
        lassign $args key value objects
        set pairs [list $key $value]
    }
    foreach object $objects {
        foreach {key value} $pairs {
            set ::stub_prop($object,$key) $value
            record PROP $object $key $value
            if {![string match /* $object]} {
                stub_persist [list set ::stub_prop($object,$key) $value]
            }
        }
    }
}

proc get_property {key object} {
    if {[info exists ::stub_prop($object,$key)]} {
        return $::stub_prop($object,$key)
    }
    if {$key eq "CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"} {
        return [format %.6f [stub_get $object CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ 50]]
    }
    error "stub: no property $key on $object"
}

proc update_ip_catalog {args} {
    record CALL update_ip_catalog {*}$args
    foreach dir [stub_get $::stub_project_name ip_repo_paths {}] {
        if {[file isfile [file join $dir component.xml]]} {
            lappend ::stub_catalog xilinx.com:hls:seizure_accel:1.0
        }
    }
}

proc get_ipdefs {args} {
    set found {}
    foreach vlnv $::stub_catalog {
        if {[string match [lindex $args end] $vlnv]} {
            lappend found $vlnv
        }
    }
    return $found
}

proc add_files {args} {
    record CALL add_files {*}$args
    foreach path [lindex [stub_options $args {-norecurse}] 1] {
        if {![file isfile $path]} {
            error "stub: add_files: no file $path"
        }
        lappend ::stub_files $path
    }
}

proc update_compile_order {args} {
    record CALL update_compile_order {*}$args
}

# --- Block design ------------------------------------------------------------------------

proc create_bd_design {name} {
    record CALL create_bd_design $name
    set ::stub_bd $name
    stub_persist [list set ::stub_bd $name]
}

proc create_bd_cell {args} {
    record CALL create_bd_cell {*}$args
    lassign [stub_options $args {}] options rest
    set name [lindex $rest end]
    if {[info exists ::stub_cells($name)]} {
        error "stub: a cell $name exists already"
    }
    switch -- [dict get $options -type] {
        ip {
            set vlnv [dict get $options -vlnv]
            if {[lsearch -exact $::stub_catalog $vlnv] < 0} {
                error "stub: the IP catalog has no $vlnv"
            }
            set type [lindex [split $vlnv :] 2]
        }
        module {
            set type [dict get $options -reference]
            if {[lsearch -glob $::stub_files */$type.v] < 0} {
                error "stub: no source file holds module $type"
            }
        }
    }
    set ::stub_cells($name) $type
    record CELL $name $type
    return /$name
}

proc get_bd_cells {args} {
    set name [string trimleft [lindex $args end] /]
    if {[info exists ::stub_cells($name)]} {
        return /$name
    }
    return ""
}

proc get_bd_pins {args} {
    return [stub_pin [lindex $args end] pins]
}

proc get_bd_intf_pins {args} {
    return [stub_pin [lindex $args end] intfs]
}

proc apply_bd_automation {args} {
    record CALL apply_bd_automation {*}$args
    lassign [stub_options $args {}] options rest
    if {[dict get [dict get $options -config] apply_board_preset]
            && [stub_get $::stub_project_name board_part ""] eq ""} {
        error "stub: apply_board_preset needs the project's board_part"
    }
}

proc connect_bd_net {args} {
    foreach pin $args {
        if {$pin eq ""} {
            error "stub: connect_bd_net got an empty pin"
        }
    }
    record NET {*}$args
}

proc connect_bd_intf_net {args} {
    if {[llength $args] != 2 || [lsearch -exact $args ""] >= 0} {
        error "stub: connect_bd_intf_net needs two interface pins, got: $args"
    }
    record INTF {*}$args
}

foreach command {assign_bd_address validate_bd_design save_bd_design} {
    proc $command {args} "record CALL $command {*}\$args"
}

proc stub_bd_dir {} {
    return [file join $::stub_project_dir $::stub_project_name.gen sources_1 bd $::stub_bd]
}

proc get_files {name} {
    return [file join $::stub_project_dir $::stub_project_name.srcs sources_1 bd $::stub_bd $name]
}

proc generate_target {args} {
    record CALL generate_target {*}$args
    file mkdir [file join [stub_bd_dir] hw_handoff]
    set out [open [file join [stub_bd_dir] hw_handoff $::stub_bd.hwh] w]
    puts $out "stub handoff"
    close $out
}

proc make_wrapper {args} {
    record CALL make_wrapper {*}$args
    file mkdir [file join [stub_bd_dir] hdl]
    set wrapper [file join [stub_bd_dir] hdl ${::stub_bd}_wrapper.v]
    close [open $wrapper w]
    return $wrapper
}

# --- Runs and reports --------------------------------------------------------------------

proc get_runs {name} {
    return $name
}

proc reset_run {run} {
    record CALL reset_run $run
}

proc launch_runs {args} {
    record CALL launch_runs {*}$args
    lassign [stub_options $args {}] options rest
    set run [lindex $rest 0]
    set dir [file join $::stub_project_dir $::stub_project_name.runs $run]
    file mkdir $dir
    set ::stub_prop($run,DIRECTORY) $dir
    if {$run eq [stub_env STUB_FAIL_RUN]} {
        set ::stub_prop($run,STATUS) [expr {[string match impl* $run] ? "route_design ERROR" : "synth_design ERROR"}]
        set ::stub_prop($run,PROGRESS) "0%"
        return
    }
    set ::stub_prop($run,PROGRESS) "100%"
    if {[dict exists $options -to_step]} {
        set ::stub_prop($run,STATUS) "[dict get $options -to_step] Complete!"
        set top [stub_get sources_1 top unknown_top]
        set out [open [file join $dir $top.bit] w]
        puts $out "stub bitstream"
        close $out
    } else {
        set ::stub_prop($run,STATUS) "synth_design Complete!"
    }
}

foreach command {wait_on_run open_run} {
    proc $command {args} "record CALL $command {*}\$args"
}

foreach command {report_utilization report_timing_summary report_power} {
    proc $command {args} "
        record CALL $command {*}\$args
        set out \[open \[dict get \[lindex \[stub_options \$args {}\] 0\] -file\] w\]
        puts \$out {stub $command}
        close \$out
    "
}

# --- Exit --------------------------------------------------------------------------------

rename exit stub_real_exit
proc exit {{status 0}} {
    foreach cell [lsort [array names ::stub_cells]] {
        record PINS $cell {*}[cell_pins $cell pins]
        record INTFS $cell {*}[cell_pins $cell intfs]
    }
    record EXIT $status
    close $::stub_log
    stub_real_exit $status
}

if {[catch {source $stub_script} message]} {
    puts stderr "stub: $stub_script raised: $::errorInfo"
    record ERROR $message
    exit 1
}
exit 0
