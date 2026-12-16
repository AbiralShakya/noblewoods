package gemmini

import chisel3._
import circt.stage.ChiselStage
import java.nio.file.{Files, Path}

/** Elaborate only Gemmini's compute mesh, weight-stationary unless another dataflow is named. */
object CharacterizeMesh {
  def main(args: Array[String]): Unit = {
    require(args.length == 5 || args.length == 8 || args.length == 9,
      "expected FORMAT ROWS COLUMNS TILE_LATENCY OUTPUT [TILE_ROWS TILE_COLUMNS OUTPUT_DELAY [DATAFLOW]]")
    val Array(format, rows, columns, tileLatency, output) = args.take(5)
    val r = rows.toInt
    val c = columns.toInt
    val Array(tileRows, tileColumns, outputDelay) =
      if (args.length >= 8) args.slice(5, 8).map(_.toInt) else Array(1, 1, 0)
    val dataflow = if (args.length == 9) args(8) match {
      case "ws" => Dataflow.WS
      case "os" => Dataflow.OS
      case "both" => Dataflow.BOTH
      case other => throw new IllegalArgumentException(s"unsupported dataflow: ${other}")
    } else Dataflow.WS
    require(r > 0 && c > 0 && tileRows > 0 && tileColumns > 0)
    require(r % tileRows == 0 && c % tileColumns == 0)
    def mesh[T <: Data : Arithmetic](operand: T, accumulator: T): Mesh[T] =
      new Mesh(operand, operand, accumulator, accumulator, dataflow,
        tree_reduction = false, tile_latency = tileLatency.toInt, max_simultaneous_matmuls = 2,
        output_delay = outputDelay, tileRows = tileRows, tileColumns = tileColumns,
        meshRows = r / tileRows, meshColumns = c / tileColumns)
    val rtl = format match {
      case "int8" =>
        import Arithmetic.SIntArithmetic._
        ChiselStage.emitSystemVerilog(mesh(SInt(8.W), SInt(32.W)))
      case "bf16" =>
        import Arithmetic.FloatArithmetic._
        ChiselStage.emitSystemVerilog(mesh(Float(8, 8), Float(8, 24)))
      case _ => throw new IllegalArgumentException(s"unsupported format: ${format}")
    }
    Files.writeString(Path.of(output), rtl)
  }
}
