uniform bool comb;
uniform vec2 leakage; // C into Y (artifacts), Y into C (fringing)
vec3 pixelYuv(vec2 pos) { return toYuv(READ(source, pos / size).rgb); }
// Four successive scalar composite voltages. Fuse the transmitter and
// receiver to keep the oversampled waveform in GPU registers on mobile.
vec4 modulate(vec3 first, vec3 last, vec4 cs, vec4 sn) {
  return vec4(first.xx,last.xx) + vec4(first.yy,last.yy)*cs + vec4(first.zz,last.zz)*sn;
}
void main() {
  vec2 p = gl_FragCoord.xy;
  vec3 clean = pixelYuv(p);
  if (leakage.x == 0.0 && leakage.y == 0.0) {
    OUT = packChannels(clean.x, clean.yz, clean.x);
    return;
  }
  vec3 left = pixelYuv(p-vec2(1.,0.)), right = pixelYuv(p+vec2(1.,0.));
  float start = angle(floor(p.x)*8. - 2., floor(p.y));
  vec4 phases = start + vec4(0.,1.,2.,3.) * (tau / 12.0);
  vec4 cs = cos(phases), sn = sin(phases);
  vec4 cs1 = -.5*cs - .8660254*sn, sn1 = -.5*sn + .8660254*cs;
  vec4 cs2 = -.5*cs + .8660254*sn, sn2 = -.5*sn - .8660254*cs;
  // Eight centre samples, two from each neighbour. Clamp colour at
  // horizontal borders while continuing the oscillator through the window.
  vec4 a = modulate(left, clean, cs, sn);
  vec4 b = modulate(clean, clean, cs1, sn1);
  vec4 c = modulate(clean, right, cs2, sn2);
  float y = dot(a + b + c, vec4(1.0 / 12.0));
  float centre = b.y;
  vec4 ya = vec4(left.xx,clean.xx), yb = vec4(clean.x), yc = vec4(clean.xx,right.xx);
  if (comb && p.y > 1.0) {
    // The previous line lags by FOUR clocks (120 degrees), not half a
    // cycle. Delay it two more samples before taking the sum/difference.
    vec3 pl = pixelYuv(p-vec2(1.,1.)), pc = pixelYuv(p-vec2(0.,1.));
    vec4 prevA = modulate(pl, pl, -cs, -sn);
    vec4 prevB = modulate(pc, pc, -cs1, -sn1), prevC = modulate(pc, pc, -cs2, -sn2);
    y = .5 * (centre + prevB.y);
    a = .5 * (a - prevA); b = .5 * (b - prevB); c = .5 * (c - prevC);
    ya = .5 * (ya-pl.x); yb = .5 * (yb-pc.x); yc = .5 * (yc-pc.x);
  }
  // Remove (or boost) just the luminance contribution to the colour
  // detector when adjusting fringing. At composite defaults only the
  // encoded signal feeds both detectors.
  a += (leakage.y-1.) * ya; b += (leakage.y-1.) * yb; c += (leakage.y-1.) * yc;
  vec2 uv = vec2(dot(a,cs)+dot(b,cs1)+dot(c,cs2), dot(a,sn)+dot(b,sn1)+dot(c,sn2)) / 6.0;
  OUT = packChannels(mix(clean.x, y, leakage.x), uv, centre);
}
