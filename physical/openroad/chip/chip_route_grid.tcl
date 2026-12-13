# Store the desired tile in the design database. The OpenROAD source patch
# reads it through dbBlock::getGCellTileSize without changing layer tracks.
set block [ord::get_db_block]
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
set target [expr {round($nw_route_tile_um * $dbu)}]
set native [$block getGCellTileSize]
set tile [expr {max($target, $native)}]
odb::dbIntProperty_create $block global_route_tile_dbu $tile
if {[$block getGCellTileSize] != $tile} {
  error "OpenROAD must support global_route_tile_dbu. Apply openroad-gcell.patch to the pinned source."
}
puts "NW_GCELL_NATIVE_TILE_DBU $native"
puts "NW_GCELL_TILE_DBU $tile"
