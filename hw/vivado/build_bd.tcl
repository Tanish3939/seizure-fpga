# Block design for the PYNQ-Z2 overlay (SPEC.md, Task 8.1; hardware contract H7; decisions
# D82). `make bitstream` runs it from hw/build/, so that Vivado's logs land there, then runs
# build_bitstream.tcl and hw/scripts/check_impl.py. By hand, from the repository root:
#
#   make hls-params && cd hw/build && vivado -mode batch -nojournal -log build_bd.log \
#       -source ../vivado/build_bd.tcl
#
# It makes a fresh project, hw/build/vivado, for the part in hw/build/vivado_params.tcl
# (which hw/scripts/gen_params.py writes from the config). It adds the seizure_accel IP
# that `make ip` exported to hw/build/ip/ and the counter hw/rtl/cycle_counter.v, then
# builds the block design seizure_bd:
#
#   processing_system7_0  FCLK_CLK0 at hw.clock_mhz; M_AXI_GP0, S_AXI_HP0 (64-bit), IRQ_F2P
#   ctrl_interconnect     AXI Interconnect: GP0 to the registers of axi_dma_0 and seizure_accel_0
#   axi_dma_0             simple mode, MM2S and S2MM, 32-bit streams, 23-bit length (H7)
#   seizure_accel_0       s_in from the MM2S stream, s_out to the S2MM stream
#   cycle_counter_0       free-running 64-bit counter driving seizure_accel_0/timestamp
#   mem_smartconnect      SmartConnect: the DMA's two masters to S_AXI_HP0
#   irq_concat            In0 MM2S, In1 S2MM, In2 seizure_accel_0, to IRQ_F2P
#   rst_fclk0             processor system reset; every block runs on FCLK_CLK0
#
# The cell names axi_dma_0 and seizure_accel_0 are fixed: the PYNQ driver finds the cells
# by name in the .hwh. The Zynq PS takes the PYNQ-Z2's settings from its board files when
# Vivado finds them; it also searches VIVADO_BOARD_REPO (docs/vivado_cloud_session.md). It
# falls back on hw/vivado/pynq_z2_ps7_preset.tcl, a preset as Vivado's PS7 dialog saves it
# (a proc apply_preset returning CONFIG.* pairs). With neither, it stops. It writes which
# one it used to hw/build/out/reports/build_info.txt.
#
# Tcl 8.5 only: Vivado's interpreter. tests/hw/test_vivado_tcl.py runs this script under
# tclsh with stand-ins for the Vivado commands.

proc fail {message} {
    puts stderr "build_bd.tcl: $message"
    exit 2
}

proc env_or {name fallback} {
    if {[info exists ::env($name)] && [string trim $::env($name)] ne ""} {
        return [string trim $::env($name)]
    }
    return $fallback
}

# The repository root: VIVADO_ROOT from the Makefile, else two levels above this script.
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

set ip_dir [file join $root hw build ip]
if {![file isfile [file join $ip_dir component.xml]]} {
    fail "no exported IP in $ip_dir: run make ip (Phase 7) first"
}
set rtl_file [file join $root hw rtl cycle_counter.v]
set preset_file [file join $root hw vivado pynq_z2_ps7_preset.tcl]
set proj_dir [file join $root hw build vivado]
set reports_dir [file join $root hw build out reports]
set proj_name seizure_accel
set bd_name seizure_bd

# Board repositories to search: VIVADO_BOARD_REPO, then the store that Vivado's own board
# installer (Tools > Vivado Store) fills. Set before the project, as Vivado requires.
set repos {}
set board_repo [env_or VIVADO_BOARD_REPO ""]
if {$board_repo ne ""} {
    if {![file isdirectory $board_repo]} {
        fail "VIVADO_BOARD_REPO is \"$board_repo\", which is not a directory"
    }
    lappend repos [file normalize $board_repo]
}
set home [env_or HOME ""]
if {$home ne ""} {
    set store [file join $home .Xilinx Vivado [version -short] xhub board_store]
    if {[file isdirectory $store]} {
        lappend repos [file normalize $store]
    }
}
if {[llength $repos]} {
    set_param board.repoPaths $repos
}

create_project $proj_name $proj_dir -part $VIVADO_PART -force
set board_part [lindex [lsort -dictionary [get_board_parts -quiet "*:${VIVADO_BOARD}:*"]] end]
if {$board_part ne ""} {
    set_property board_part $board_part [current_project]
    set ps7_source "board files $board_part"
} elseif {[file isfile $preset_file]} {
    set ps7_source "preset hw/vivado/pynq_z2_ps7_preset.tcl"
} else {
    fail "Vivado found no $VIVADO_BOARD board files (searched [join $repos {, }]; set\
        VIVADO_BOARD_REPO to the folder holding them) and there is no $preset_file"
}
puts "build_bd.tcl: Zynq PS settings from $ps7_source"

set_property ip_repo_paths [list $ip_dir] [current_project]
update_ip_catalog -rebuild
add_files -norecurse $rtl_file
update_compile_order -fileset sources_1

# The newest version of an IP that the catalog holds.
proc ip_vlnv {pattern} {
    set found [lsort -dictionary [get_ipdefs -all $pattern]]
    if {![llength $found]} {
        fail "the IP catalog has no $pattern"
    }
    return [lindex $found end]
}

proc ip_cell {pattern name} {
    return [create_bd_cell -type ip -vlnv [ip_vlnv $pattern] $name]
}

# A pin or interface pin that must exist. Vivado only warns about a missing one and would
# leave a block unconnected until validation.
proc pin {path} {
    set found [get_bd_pins -quiet $path]
    if {[llength $found] != 1} {
        fail "the block design has no pin $path"
    }
    return $found
}

proc intf {path} {
    set found [get_bd_intf_pins -quiet $path]
    if {[llength $found] != 1} {
        fail "the block design has no interface pin $path"
    }
    return $found
}

proc pins {paths} {
    set found {}
    foreach path $paths {
        lappend found [pin $path]
    }
    return $found
}

create_bd_design $bd_name

# The Zynq PS. Its DDR and fixed MIO pins become the design's ports.
set ps7 [ip_cell xilinx.com:ip:processing_system7:* processing_system7_0]
if {$board_part ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps7
} else {
    source $preset_file
    if {[info commands apply_preset] eq ""} {
        fail "$preset_file defines no proc apply_preset"
    }
    set_property -dict [apply_preset $ps7] $ps7
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} $ps7
}
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $VIVADO_FCLK_MHZ \
    CONFIG.PCW_USE_M_AXI_GP0 1 \
    CONFIG.PCW_USE_S_AXI_HP0 1 \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64 \
    CONFIG.PCW_USE_FABRIC_INTERRUPT 1 \
    CONFIG.PCW_IRQ_F2P_INTR 1 \
] $ps7

# The DMA, in simple mode (H7, Task 8.1).
set dma [ip_cell xilinx.com:ip:axi_dma:* axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg 0 \
    CONFIG.c_sg_length_width 23 \
    CONFIG.c_include_mm2s 1 \
    CONFIG.c_include_s2mm 1 \
    CONFIG.c_m_axis_mm2s_tdata_width 32 \
    CONFIG.c_s_axis_s2mm_tdata_width 32 \
    CONFIG.c_mm2s_burst_size 16 \
    CONFIG.c_s2mm_burst_size 16 \
] $dma

ip_cell *:seizure_accel:* seizure_accel_0
create_bd_cell -type module -reference cycle_counter cycle_counter_0

set ctrl [ip_cell xilinx.com:ip:axi_interconnect:* ctrl_interconnect]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 2] $ctrl
set mem [ip_cell xilinx.com:ip:smartconnect:* mem_smartconnect]
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI 1] $mem
set irq [ip_cell xilinx.com:ip:xlconcat:* irq_concat]
set_property -dict [list CONFIG.NUM_PORTS 3] $irq
ip_cell xilinx.com:ip:proc_sys_reset:* rst_fclk0

# Control: GP0 to the DMA's registers and the accelerator's control port.
connect_bd_intf_net [intf processing_system7_0/M_AXI_GP0] [intf ctrl_interconnect/S00_AXI]
connect_bd_intf_net [intf ctrl_interconnect/M00_AXI] [intf axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [intf ctrl_interconnect/M01_AXI] [intf seizure_accel_0/s_axi_control]
# Data: the DMA's memory masters to HP0.
connect_bd_intf_net [intf axi_dma_0/M_AXI_MM2S] [intf mem_smartconnect/S00_AXI]
connect_bd_intf_net [intf axi_dma_0/M_AXI_S2MM] [intf mem_smartconnect/S01_AXI]
connect_bd_intf_net [intf mem_smartconnect/M00_AXI] [intf processing_system7_0/S_AXI_HP0]
# Streams (Task 8.1).
connect_bd_intf_net [intf axi_dma_0/M_AXIS_MM2S] [intf seizure_accel_0/s_in]
connect_bd_intf_net [intf seizure_accel_0/s_out] [intf axi_dma_0/S_AXIS_S2MM]

# One clock, FCLK_CLK0, for every block, so nothing crosses a clock domain.
connect_bd_net [pin processing_system7_0/FCLK_CLK0] {*}[pins {
    processing_system7_0/M_AXI_GP0_ACLK processing_system7_0/S_AXI_HP0_ACLK
    ctrl_interconnect/ACLK ctrl_interconnect/S00_ACLK
    ctrl_interconnect/M00_ACLK ctrl_interconnect/M01_ACLK
    mem_smartconnect/aclk
    axi_dma_0/s_axi_lite_aclk axi_dma_0/m_axi_mm2s_aclk axi_dma_0/m_axi_s2mm_aclk
    seizure_accel_0/ap_clk cycle_counter_0/clk rst_fclk0/slowest_sync_clk
}]
# One reset, synchronised to FCLK_CLK0. The counter resets with the accelerator.
connect_bd_net [pin processing_system7_0/FCLK_RESET0_N] [pin rst_fclk0/ext_reset_in]
connect_bd_net [pin rst_fclk0/interconnect_aresetn] [pin ctrl_interconnect/ARESETN]
connect_bd_net [pin rst_fclk0/peripheral_aresetn] {*}[pins {
    ctrl_interconnect/S00_ARESETN ctrl_interconnect/M00_ARESETN ctrl_interconnect/M01_ARESETN
    mem_smartconnect/aresetn axi_dma_0/axi_resetn
    seizure_accel_0/ap_rst_n cycle_counter_0/rst_n
}]
connect_bd_net [pin cycle_counter_0/count] [pin seizure_accel_0/timestamp]
# Interrupts: the DMA's two, then the accelerator's (H7).
connect_bd_net [pin axi_dma_0/mm2s_introut] [pin irq_concat/In0]
connect_bd_net [pin axi_dma_0/s2mm_introut] [pin irq_concat/In1]
connect_bd_net [pin seizure_accel_0/interrupt] [pin irq_concat/In2]
connect_bd_net [pin irq_concat/dout] [pin processing_system7_0/IRQ_F2P]

assign_bd_address
validate_bd_design
save_bd_design

set bd_file [get_files $bd_name.bd]
generate_target all $bd_file
add_files -norecurse [make_wrapper -files $bd_file -top]
set_property top ${bd_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

if {[catch {get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ $ps7} fclk_actual]} {
    set fclk_actual unknown
}
file mkdir $reports_dir
set info [open [file join $reports_dir build_info.txt] w]
puts $info "vivado: [version -short]"
puts $info "part: $VIVADO_PART"
puts $info "ps7_settings: $ps7_source"
puts $info "fclk0_mhz: $VIVADO_FCLK_MHZ"
puts $info "fclk0_actual_mhz: $fclk_actual"
close $info
close_project
puts "build_bd.tcl: block design $bd_name written to $proj_dir"
exit 0
