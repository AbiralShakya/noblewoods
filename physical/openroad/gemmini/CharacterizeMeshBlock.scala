package gemmini

import chisel3._
import chisel3.util._
import _root_.circt.stage.ChiselStage
import java.nio.file.{Files, Path}

/** A group of Gemmini's single-PE tiles laid out as one hard macro.
  *
  * Each tile input carries the registers of Mesh's tile hop, exactly as in Mesh. Inside a Mesh
  * the first tile row is special: its partial sums, control, valid, ID and last bits wait one tile
  * hop, while later rows also wait for the MAC pipeline. Every block treats its first row as a later
  * row, so identical blocks abut. The assembled mesh delays its own inputs by the MAC pipeline
  * depth instead, which is the same circuit with a uniformly later schedule.
  */
class MeshBlock[T <: Data : Arithmetic](inputType: T, outputType: T, accType: T, tileLatency: Int,
                                        maxMatmuls: Int, peLatency: Int,
                                        val blockRows: Int, val blockColumns: Int) extends Module {
  private val idType = UInt(log2Up(maxMatmuls).W)
  val io = IO(new Bundle {
    val in_a = Input(Vec(blockRows, Vec(1, inputType)))
    val in_b = Input(Vec(blockColumns, Vec(1, outputType)))
    val in_d = Input(Vec(blockColumns, Vec(1, outputType)))
    val in_control = Input(Vec(blockColumns, Vec(1, new PEControl(accType))))
    val in_id = Input(Vec(blockColumns, Vec(1, idType)))
    val in_last = Input(Vec(blockColumns, Vec(1, Bool())))
    val in_valid = Input(Vec(blockColumns, Vec(1, Bool())))
    val out_a = Output(Vec(blockRows, Vec(1, inputType)))
    val out_b = Output(Vec(blockColumns, Vec(1, outputType)))
    val out_c = Output(Vec(blockColumns, Vec(1, outputType)))
    val out_control = Output(Vec(blockColumns, Vec(1, new PEControl(accType))))
    val out_id = Output(Vec(blockColumns, Vec(1, idType)))
    val out_last = Output(Vec(blockColumns, Vec(1, Bool())))
    val out_valid = Output(Vec(blockColumns, Vec(1, Bool())))
  })
  // The one-block characterization wrapper consumes only the external mesh
  // outputs. Keep the complete interface used by interior mesh instances.
  dontTouch(io)
  dontTouch(reset)

  val tiles = Seq.fill(blockRows, blockColumns)(Module(new Tile(inputType, inputType, outputType, accType,
    Dataflow.WS, false, maxMatmuls, 1, 1, peLatency)))
  private val horizontal = tileLatency + 1
  private val vertical = horizontal + peLatency

  private def pipe[D <: Data](valid: Bool, t: D, latency: Int): D =
    chisel3.withReset(false.B) { Pipe(valid, t, latency).bits }

  for (r <- 0 until blockRows) {
    tiles(r).foldLeft(io.in_a(r)) { case (in_a, tile) =>
      tile.io.in_a := ShiftRegister(in_a, horizontal)
      tile.io.out_a
    }
    io.out_a(r) := tiles(r).last.io.out_a
  }

  for (c <- 0 until blockColumns) {
    val column = tiles.map(_(c))
    val sources = (io.in_b(c), io.in_d(c), io.in_control(c), io.in_id(c), io.in_last(c), io.in_valid(c)) +:
      column.init.map(t => (t.io.out_b, t.io.out_c, t.io.out_control, t.io.out_id, t.io.out_last, t.io.out_valid))
    for ((tile, (b, d, control, id, last, valid)) <- column.zip(sources)) {
      val bValid = VecInit(valid.map(v => ShiftRegister(v, peLatency)))
      tile.io.in_b := pipe(bValid.head, b, horizontal)
      tile.io.in_d := pipe(valid.head, d, vertical)
      (tile.io.in_control, control, valid).zipped.foreach { case (tileControl, ctrl, v) =>
        tileControl.shift := pipe(v, ctrl.shift, vertical)
        tileControl.dataflow := pipe(v, ctrl.dataflow, vertical)
        tileControl.propagate := pipe(v, ctrl.propagate, vertical)
      }
      tile.io.in_valid := ShiftRegister(valid, vertical)
      tile.io.in_id := ShiftRegister(id, vertical)
      tile.io.in_last := ShiftRegister(last, vertical)
    }
    val bottom = column.last.io
    io.out_b(c) := bottom.out_b
    io.out_c(c) := bottom.out_c
    io.out_control(c) := bottom.out_control
    io.out_id(c) := bottom.out_id
    io.out_last(c) := bottom.out_last
    io.out_valid(c) := bottom.out_valid
  }
  assert(!tiles.flatten.map(_.io.bad_dataflow).reduce(_ || _))
}

/** A weight-stationary Mesh assembled from identical MeshBlocks, with Mesh's ports.
  *
  * The mesh inputs wait peLatency cycles before the first block row and the outputs other than b wait
  * peLatency cycles after the last. Retired results then match Mesh with output_delay = peLatency.
  */
class BlockMesh[T <: Data : Arithmetic](inputType: T, outputType: T, accType: T, tileLatency: Int,
                                        peLatency: Int, rows: Int, columns: Int,
                                        blockRows: Int, blockColumns: Int) extends Module {
  require(rows % blockRows == 0 && columns % blockColumns == 0)
  override def desiredName = "Mesh"
  private val maxMatmuls = 2
  private val idType = UInt(log2Up(maxMatmuls).W)
  val io = IO(new Bundle {
    val in_a = Input(Vec(rows, Vec(1, inputType)))
    val in_b = Input(Vec(columns, Vec(1, inputType)))
    val in_d = Input(Vec(columns, Vec(1, inputType)))
    val in_control = Input(Vec(columns, Vec(1, new PEControl(accType))))
    val in_id = Input(Vec(columns, Vec(1, idType)))
    val in_last = Input(Vec(columns, Vec(1, Bool())))
    val out_b = Output(Vec(columns, Vec(1, outputType)))
    val out_c = Output(Vec(columns, Vec(1, outputType)))
    val in_valid = Input(Vec(columns, Vec(1, Bool())))
    val out_valid = Output(Vec(columns, Vec(1, Bool())))
    val out_control = Output(Vec(columns, Vec(1, new PEControl(accType))))
    val out_id = Output(Vec(columns, Vec(1, idType)))
    val out_last = Output(Vec(columns, Vec(1, Bool())))
  })
  val gridRows = rows / blockRows
  val gridColumns = columns / blockColumns
  val blocks = Seq.tabulate(gridRows, gridColumns) { (i, j) =>
    val block = Module(new MeshBlock(inputType, outputType, accType, tileLatency, maxMatmuls, peLatency,
      blockRows, blockColumns))
    block.suggestName(s"block_${i}_${j}")
    block
  }
  for (i <- 0 until gridRows; j <- 0 until gridColumns; r <- 0 until blockRows) {
    blocks(i)(j).io.in_a(r) :=
      (if (j == 0) ShiftRegister(io.in_a(i * blockRows + r), peLatency) else blocks(i)(j - 1).io.out_a(r))
  }
  for (i <- 0 until gridRows; j <- 0 until gridColumns; c <- 0 until blockColumns) {
    val block = blocks(i)(j).io
    val column = j * blockColumns + c
    if (i == 0) {
      block.in_b(c) := ShiftRegister(io.in_b(column), peLatency)
      block.in_d(c) := io.in_d(column)
      block.in_control(c) := io.in_control(column)
      block.in_id(c) := io.in_id(column)
      block.in_last(c) := io.in_last(column)
      block.in_valid(c) := io.in_valid(column)
    } else {
      val above = blocks(i - 1)(j).io
      block.in_b(c) := above.out_b(c)
      block.in_d(c) := above.out_c(c)
      block.in_control(c) := above.out_control(c)
      block.in_id(c) := above.out_id(c)
      block.in_last(c) := above.out_last(c)
      block.in_valid(c) := above.out_valid(c)
    }
    if (i == gridRows - 1) {
      io.out_b(column) := block.out_b(c)
      io.out_c(column) := ShiftRegister(block.out_c(c), peLatency)
      io.out_control(column) := ShiftRegister(block.out_control(c), peLatency)
      io.out_id(column) := ShiftRegister(block.out_id(c), peLatency)
      io.out_last(column) := ShiftRegister(block.out_last(c), peLatency)
      io.out_valid(column) := ShiftRegister(block.out_valid(c), peLatency)
    }
  }
}

/** Elaborate a weight-stationary mesh built from identical blocks of single-PE tiles. */
object CharacterizeMeshBlock {
  def main(args: Array[String]): Unit = {
    require(args.length == 8,
      "expected FORMAT ROWS COLUMNS BLOCK_ROWS BLOCK_COLUMNS TILE_LATENCY PE_LATENCY OUTPUT")
    val format = args(0)
    val Seq(r, c, br, bc, tl, pe) = args.slice(1, 7).toSeq.map(_.toInt)
    require(r > 0 && c > 0 && br > 0 && bc > 0 && tl >= 0 && pe >= 0 && r % br == 0 && c % bc == 0)
    require(pe == 0 || format == "bf16", "only the BF16 MAC has pipelined variants")
    def mesh[T <: Data : Arithmetic](operand: T, accumulator: T) =
      new BlockMesh(operand, accumulator, accumulator, tl, pe, r, c, br, bc)
    val rtl = format match {
      case "int8" =>
        import Arithmetic.SIntArithmetic._
        ChiselStage.emitSystemVerilog(mesh(SInt(8.W), SInt(32.W)))
      case "bf16" =>
        import Arithmetic.FloatArithmetic._
        ChiselStage.emitSystemVerilog(mesh(Float(8, 8), Float(8, 24)))
      case _ => throw new IllegalArgumentException(s"unsupported format: ${format}")
    }
    Files.writeString(Path.of(args(7)), rtl)
  }
}
