package gemmini

import circt.stage.ChiselStage
import java.nio.file.{Files, Path}

/** Elaborate a weight-stationary Mesh with Rocket Chip's pipelined BF16 FMA. */
object CharacterizeRocketMesh {
  def main(args: Array[String]): Unit = {
    require(args.length == 6, "expected ROWS COLUMNS TILE_LATENCY OUTPUT OUTPUT_DELAY PE_LATENCY")
    val Array(rows, columns, tileLatency, output, outputDelay, peLatency) = args
    require(Set(1, 2).contains(peLatency.toInt))
    import Arithmetic.FloatArithmetic._
    val operand = Float(8, 8)
    val accumulator = Float(8, 24)
    val rtl = ChiselStage.emitSystemVerilog(
      new Mesh(operand, operand, accumulator, accumulator, Dataflow.WS,
        tree_reduction = false, tile_latency = tileLatency.toInt, max_simultaneous_matmuls = 2,
        output_delay = outputDelay.toInt, tileRows = 1, tileColumns = 1,
        meshRows = rows.toInt, meshColumns = columns.toInt, pe_latency = peLatency.toInt))
    Files.writeString(Path.of(output), rtl)
  }
}
