package gemmini

import chisel3._
import freechips.rocketchip.tile.MulAddRecFNPipe
import hardfloat._

/** Keep Gemmini's recoding, widening and rounding at the Rocket Chip FMA boundary. */
object RocketFloatMac {
  def apply(a: Float, b: Float, c: Float, valid: Bool, latency: Int): Float = {
    val exp = c.expWidth
    val sig = c.sigWidth
    def recode(x: Float): UInt =
      if (x.isRecoded) x.bits else recFNFromFN(x.expWidth, x.sigWidth, x.bits)

    def widen(x: Float): UInt = {
      val resize = Module(new RecFNToRecFN(x.expWidth, x.sigWidth, exp, sig))
      resize.io.in := recode(x)
      resize.io.roundingMode := consts.round_near_even
      resize.io.detectTininess := consts.tininess_afterRounding
      resize.io.out
    }

    val mac = Module(new MulAddRecFNPipe(latency, exp, sig))
    mac.io.validin := valid
    mac.io.op := 0.U
    mac.io.a := widen(a)
    mac.io.b := widen(b)
    mac.io.c := recode(c)
    mac.io.roundingMode := consts.round_near_even
    mac.io.detectTininess := consts.tininess_afterRounding
    val out = Wire(Float(exp, sig, c.isRecoded))
    out.bits := (if (out.isRecoded) mac.io.out else fNFromRecFN(exp, sig, mac.io.out))
    out
  }
}
