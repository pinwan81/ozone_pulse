import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image

# =========================================================
# ozone_time.py の修正版
#
# 主な修正点:
#  [修正1] Beer-Lambert の伝搬で集光プロファイルが失われていた問題
#          -> I(y,z) = I_zy_base(y,z) * I_t * exp(-σ ∫ n dz) に変更
#  [修正2] オゾン分解係数 B の桁 (約 4×10^5 倍小さかった)
#          -> B_eff = Φ σ / (hν) [cm^2/J] を物理定数から算出
#  [修正3] アニメーション 1 フレームごとに dt 1 回分しか進めていなかった問題
#          -> 全時間ステップを積分し、表示フレームだけ描画
#  [修正4] 陽的オイラー法 (B·I·dt が最大約 0.6 で不安定)
#          -> 解析解 n ← n·exp(-B_eff·I·dt) で更新 (無条件安定)
#  [修正5] Python 二重ループ (約 0.4 s/フレーム)
#          -> numpy の cumsum で z 方向の光学的厚さを一括計算
#  [追加]  酸素原子 (O ラジカル) 数密度を ΔO3 から算出し表示
#  [変更]  計算範囲を z = ±10 mm に拡大。y はビーム半径で規格化した η = y/w_y(z) 格子
#          出力は上段 z = ±10 mm、下段 z = ±300 µm の 2 段表示
# =========================================================

# ---------------------------------------------------------
# 1. 光学系およびパルス・エネルギーパラメータ設定
# ---------------------------------------------------------
wavelength = 266e-9         # 波長 lambda = 266 nm
f = 50e-3                   # レンズ焦点距離 f = 50 mm
diameter_in = 3.0e-3        # 初期ビーム径 = 3.0 mm (卒論)
w_in = diameter_in / 2      # 初期ビーム半径 = 1.5 mm (x方向はこれに依存)

tau_fwhm = 3.0e-9           # パルス半値全幅 3 ns (教授より)
pulse_energy = 300e-6       # パルスエネルギー = 300 µJ (卒論の処理条件)

# 焦点パラメータの計算 (y方向のみ集光)
w0y = (wavelength * f) / (np.pi * w_in)   # 焦点ウエスト半径 y (約 2.82 um)
x_R_in = (np.pi * w_in**2) / wavelength   # 入射レイリー長
x_R2y = (np.pi * w0y**2) / wavelength     # 焦点後の鉛直レイリー長 (約 94.1 um)
d2 = f / (1 + (f / x_R_in)**2)            # 焦点位置 (z ≈ 50.0 mm)

# シリンドリカルレンズ（ラインフォーカス）用の空間・時間積分ファクター
spatial_integral_factor = 0.5 * np.pi * w_in * w0y
temporal_integral_factor = (tau_fwhm / 2.0) * np.sqrt(np.pi / np.log(2))
I_peak_absolute = pulse_energy / (spatial_integral_factor * temporal_integral_factor)  # [W/m^2]

# 表示・計算用単位 (W/m^2 -> W/cm^2 換算: 1 m^2 = 10^4 cm^2)
intensity_scale = 1e-4

# ---------------------------------------------------------
# 1.5. オゾンおよび光化学反応パラメータの設定
# ---------------------------------------------------------
ozone_density_m3 = 3.7e22   # 初期オゾン数密度 [m^-3] = 3.7e16 cm^-3 (卒論の処理条件 3.67e16)
ozone_density_cm3 = ozone_density_m3 * 1e-6  # 初期オゾン数密度 [cm^-3]

sigma_abs = 9.71e-18        # オゾン吸収断面積 sigma @266 nm [cm^2] (教授より)

# 光解離の量子収率
phi_dissoc = 1.0            # O3 + hν -> O + O2 の全量子収率 (266 nm ではほぼ 1; Brock & Watson 1980, JPL 評価)
phi_O1D = 0.9               # うち O(1D) を生成する割合 (残りは O(3P))

# [修正2] オゾン分解係数 B_eff = Φ σ / (hν) [cm^2/J = cm^2/(W s)]
#   d[O3]/dt = -B_eff [O3] I    (I は W/cm^2)
#   ※ アインシュタインの B 係数 (エネルギー密度基準, m^3/(J s^2)) とは単位が異なるため、
#     そのまま代入せず、断面積から求める。
h_planck = 6.62607015e-34   # [J s]
c_light = 2.99792458e8      # [m/s]
photon_energy = h_planck * c_light / wavelength     # [J] (約 7.47e-19 J)
B_eff = phi_dissoc * sigma_abs / photon_energy      # [cm^2/J] (約 13 cm^2/J)

# レンズ〜計算領域入口までのオゾン吸収を含めるか
#   True にすると、入口までの光路 (約 5 cm) での Beer-Lambert 減衰を強度に反映する
#   (光路上のオゾン自体の分解は無視: 入口手前ではビームが太くフルエンスが小さいため)
INCLUDE_PREPATH_ABSORPTION = False


# ---------------------------------------------------------
# 2. 空間および時間グリッドの定義
# ---------------------------------------------------------
# z 方向 (伝搬方向) の計算範囲: 焦点 ±10 mm
z_half = 10e-3
dz = 2.0e-6     # z方向: 2.0 μm (1 セルの光学的厚さ σ n dz ≈ 7e-6 で十分小さい)
dz_cm = dz * 100.0
z_rel = np.arange(-z_half, z_half + dz / 2, dz)

# y 方向はビーム半径 w_y(z) で規格化した座標 η = y / w_y(z) で持つ。
#   ビーム半径は焦点で 2.82 µm、z = ±10 mm で約 300 µm と 100 倍以上変わるため、
#   y を一様格子にすると焦点を分解できる細かさ (0.05 µm) で ±750 µm を覆う必要があり、
#   格子点が約 3 万 × 1 万 = 3 億点になって計算できない。
#   η 格子ならどの z でもビームの断面を同じ点数で分解できる。
#   また、ガウシアンビームのエネルギーは η 一定の線に沿って流れるので、
#   光学的厚さを η 一定の線に沿って積分するのは物理的にも自然
#   (線の傾きは最大でも w0y/x_R2y ≈ 0.03 rad なので、経路長は dz とみなせる)。
eta_half = 2.5  # |η| ≤ 2.5 (強度は中心の e^-12.5 ≈ 4e-6 倍まで)
d_eta = 0.0125
eta = np.arange(-eta_half, eta_half + d_eta / 2, d_eta)

Z_rel, ETA = np.meshgrid(z_rel, eta)
w_y_1d = w0y * np.sqrt(1 + (z_rel / x_R2y)**2)
w_y_2d = w0y * np.sqrt(1 + (Z_rel / x_R2y)**2)

# シリンドリカルレンズによる強度分布ベース（オゾン吸収なし）[W/cm^2]
I_zy_base = I_peak_absolute * (w0y / w_y_2d) * np.exp(-2 * ETA**2) * intensity_scale

if INCLUDE_PREPATH_ABSORPTION:
    prepath_length_cm = (d2 + z_rel[0]) * 100.0
    prepath_transmission = np.exp(-sigma_abs * ozone_density_cm3 * prepath_length_cm)
    I_zy_base = I_zy_base * prepath_transmission
    print(f"入口までの透過率: {prepath_transmission:.3f} (光路 {prepath_length_cm:.2f} cm)")

# 時間ステップの定義 (dt = 0.01 ns)
dt = 0.01e-9
t_steps = np.arange(-2.0 * tau_fwhm, 2.0 * tau_fwhm + dt / 2, dt)


def temporal_profile(t):
    return np.exp(-4 * np.log(2) * (t / tau_fwhm)**2)


def local_intensity(ozone, I_t_factor):
    """[修正1][修正5] 集光プロファイル × 累積透過率 で局所強度 [W/cm^2] を計算。

    各セルには「そのセルの入口」までの光学的厚さを適用する。
    光学的厚さは η 一定の線 (ビームのエネルギーが流れる線) に沿って積分する。
    """
    optical_depth = sigma_abs * dz_cm * (np.cumsum(ozone, axis=1) - ozone)
    return I_zy_base * I_t_factor * np.exp(-optical_depth)


# アニメーション用フレーム (300コマ)
num_animation_frames = 300
frame_indices = np.linspace(0, len(t_steps) - 1, num_animation_frames, dtype=int)

# ---------------------------------------------------------
# 3. シミュレーション状態
# ---------------------------------------------------------
ozone_grid = np.full_like(Z_rel, ozone_density_cm3)
sim_step = 0   # ozone_grid が t_steps[sim_step] 時点の状態であることを示す


def advance_to(target_step):
    """[修正3][修正4] t_steps[sim_step] から t_steps[target_step] まで全ステップを積分。"""
    global sim_step
    while sim_step < target_step:
        t_mid = t_steps[sim_step] + 0.5 * dt          # 中点の強度を使用
        I_now = local_intensity(ozone_grid, temporal_profile(t_mid))
        ozone_grid[...] *= np.exp(-B_eff * I_now * dt)  # 解析解で更新
        sim_step += 1


# ---------------------------------------------------------
# 3.5. 表示用の格子 (η 格子 -> 実際の y 座標に線形補間)
# ---------------------------------------------------------
class DisplayGrid:
    """(z, η) の計算結果を、表示範囲の (z, y) 一様格子に写す。"""

    def __init__(self, z_lim, y_lim, nz, ny):
        self.z_lim, self.y_lim = z_lim, y_lim
        zd = np.linspace(-z_lim, z_lim, nz)
        yd = np.linspace(-y_lim, y_lim, ny)
        jz = np.clip(np.rint((zd - z_rel[0]) / dz).astype(int), 0, len(z_rel) - 1)
        eta_d = yd[:, None] / w_y_1d[jz][None, :]
        fi = (eta_d - eta[0]) / d_eta
        self.inside = (fi >= 0) & (fi <= len(eta) - 1)
        i0 = np.clip(np.floor(fi).astype(int), 0, len(eta) - 2)
        self.w = np.clip(fi - i0, 0.0, 1.0)
        self.i0 = i0
        self.jz = np.broadcast_to(jz[None, :], i0.shape)
        self.extent = [-z_lim * 1e6, z_lim * 1e6, -y_lim * 1e6, y_lim * 1e6]

    def map(self, field, outside_value):
        v = field[self.i0, self.jz] * (1 - self.w) + field[self.i0 + 1, self.jz] * self.w
        return np.where(self.inside, v, outside_value)


# 上段: z ±10 mm (y はその端でのビーム半径に合わせる)、下段: z ±300 µm
grid_top = DisplayGrid(z_half, eta_half * w0y * np.sqrt(1 + (z_half / x_R2y)**2), 1000, 400)
z_zoom = 300e-6
grid_bot = DisplayGrid(z_zoom, eta_half * w0y * np.sqrt(1 + (z_zoom / x_R2y)**2), 601, 400)

# ---------------------------------------------------------
# 4. 2段 × 4画面構成（レーザー強度 / オゾン濃度 / O原子濃度 / 時間波形・軸上分布）
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(26, 10))

t_initial = t_steps[frame_indices[0]]
I_t_initial = temporal_profile(t_initial)
I_initial = local_intensity(ozone_grid, I_t_initial)

rows = []
for row, (g, zunit, zscale, label) in enumerate([
    (grid_top, 'mm', 1e-3, r'$z$ = ±10 mm'),
    (grid_bot, 'μm', 1.0, r'$z$ = ±300 μm'),
]):
    a1, a2, a3 = axes[row, :3]
    ext = [e * zscale for e in g.extent[:2]] + g.extent[2:]
    zlab = rf'Propagation Distance $\Delta z$ [{zunit}]'
    ylab = r'Vertical Position $y$ [μm]'

    # 上段は焦点と端で強度が 100 倍以上違うので対数表示
    if row == 0:
        norm = LogNorm(vmin=I_zy_base.max() * 1e-4, vmax=I_zy_base.max())
        im1 = a1.imshow(np.maximum(g.map(I_initial, 0.0), 1e-30), extent=ext, origin='lower',
                        aspect='auto', cmap='inferno', norm=norm)
    else:
        im1 = a1.imshow(g.map(I_initial, 0.0), extent=ext, origin='lower', aspect='auto',
                        cmap='inferno', vmin=0.0, vmax=I_zy_base.max())
    zz = np.linspace(-g.z_lim, g.z_lim, 400)
    wz = w0y * np.sqrt(1 + (zz / x_R2y)**2) * 1e6
    a1.plot(zz * 1e6 * zscale, wz, color='white', linestyle='--', linewidth=1.2, label='Beam Radius $w_y(z)$')
    a1.plot(zz * 1e6 * zscale, -wz, color='white', linestyle='--', linewidth=1.2)
    a1.legend(loc='upper right', fontsize=8)
    fig.colorbar(im1, ax=a1, label=r'Intensity [W/cm$^2$]' + (' (log)' if row == 0 else ''))

    im2 = a2.imshow(g.map(ozone_grid, ozone_density_cm3), extent=ext, origin='lower', aspect='auto',
                    cmap='Blues', vmin=0.0, vmax=ozone_density_cm3)
    a2.set_title(r'Ozone Concentration [$O_3$] | ' + label, fontsize=12)
    fig.colorbar(im2, ax=a2, label=r'Ozone Density [cm$^{-3}$]')

    # O 原子 (O(1D)+O(3P)) 数密度: 分解した O3 1 分子につき O 原子 1 個
    #   12 ns の範囲では O + O2 + M -> O3 等の再結合 (µs オーダー) は無視できる
    im3 = a3.imshow(g.map(ozone_density_cm3 - ozone_grid, 0.0), extent=ext, origin='lower',
                    aspect='auto', cmap='Greens', vmin=0.0, vmax=ozone_density_cm3)
    a3.set_title(r'Oxygen Atom Density [O] | ' + label, fontsize=12)
    fig.colorbar(im3, ax=a3, label=r'O Density [cm$^{-3}$]')

    for a in (a1, a2, a3):
        a.set_xlabel(zlab, fontsize=11)
        a.set_ylabel(ylab, fontsize=11)
        a.grid(True, alpha=0.3)
    rows.append((g, a1, im1, im2, im3, label))

# 上段右: 時間波形
ax4 = axes[0, 3]
t_ns = t_steps * 1e9
ax4.plot(t_ns, temporal_profile(t_steps), color='crimson', linewidth=2)
time_line = ax4.axvline(t_initial * 1e9, color='cyan', linestyle='-', linewidth=1.5)
time_dot, = ax4.plot([t_initial * 1e9], [I_t_initial], marker='o', color='cyan', markersize=8)
ax4.set_xlabel('Time $t$ [ns]', fontsize=11)
ax4.set_ylabel('Normalized Intensity', color='crimson', fontsize=11)
ax4.set_title(f'Temporal Pulse Profile (FWHM = {tau_fwhm*1e9:g} ns)', fontsize=12)
ax4.set_ylim(-0.05, 1.1)
ax4.grid(True, alpha=0.3)

# 下段右: ビーム軸上 (y = 0) の O 原子密度の z 分布 (±10 mm)
ax8 = axes[1, 3]
i_axis = len(eta) // 2
axis_line, = ax8.plot(z_rel * 1e3, ozone_density_cm3 - ozone_grid[i_axis], color='green', linewidth=2,
                      label='[O] at $y$ = 0')
ax8.axhline(ozone_density_cm3, color='gray', linestyle=':', label=r'[O$_3$]$_0$')
ax8.set_xlim(-z_half * 1e3, z_half * 1e3)
ax8.set_ylim(0, ozone_density_cm3 * 1.05)
ax8.set_xlabel(r'Propagation Distance $\Delta z$ [mm]', fontsize=11)
ax8.set_ylabel(r'O Density [cm$^{-3}$]', fontsize=11)
ax8.set_title('O Atom Density on Beam Axis', fontsize=12)
ax8.legend(loc='upper right', fontsize=9)
ax8.grid(True, alpha=0.3)

plt.tight_layout()


# ---------------------------------------------------------
# 5. フレーム描画
# ---------------------------------------------------------
def draw_frame(global_idx):
    advance_to(global_idx)
    t_sec = t_steps[global_idx]
    I_t_factor = temporal_profile(t_sec)
    I_now = local_intensity(ozone_grid, I_t_factor)
    O_now = ozone_density_cm3 - ozone_grid

    for g, a1, im1, im2, im3, label in rows:
        I_disp = g.map(I_now, 0.0)
        im1.set_array(np.maximum(I_disp, 1e-30) if g is grid_top else I_disp)
        a1.set_title(f'Laser Intensity | {label} | Time: {t_sec*1e9:+.3f} ns', fontsize=12)
        im2.set_array(g.map(ozone_grid, ozone_density_cm3))
        im3.set_array(g.map(O_now, 0.0))

    t_val_ns = t_sec * 1e9
    time_line.set_xdata([t_val_ns, t_val_ns])
    time_dot.set_data([t_val_ns], [I_t_factor])
    axis_line.set_ydata(O_now[i_axis])


# ---------------------------------------------------------
# 6. 保存と実行
# ---------------------------------------------------------
# matplotlib の pillow writer は全フレームをフルカラーでメモリに溜めるため
# (2 段構成だと数 GB)、1 コマずつ 256 色に減色してから溜める。
output_dir = os.path.dirname(os.path.abspath(__file__))
gif_filepath = os.path.join(output_dir, "laser_ozone_cylindrical_simulation_300uJ.gif")
gif_dpi = 72

print(f"B_eff = {B_eff:.3f} cm^2/J,  ピーク強度 = {I_peak_absolute*intensity_scale:.3e} W/cm^2")
print(f"計算格子: η {len(eta)} 点 × z {len(z_rel)} 点, 時間 {len(t_steps)} ステップ")
print("シリンドリカルレンズ系を反映したオゾン分解・レーザー減衰シミュレーションGIFを生成中...")

fig.set_dpi(gif_dpi)
frames = []
for k, gidx in enumerate(frame_indices):
    draw_frame(gidx)
    fig.canvas.draw()
    rgb = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB')
    frames.append(rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    if (k + 1) % 50 == 0:
        print(f"  {k + 1}/{len(frame_indices)} コマ")
frames[0].save(gif_filepath, save_all=True, append_images=frames[1:], duration=int(1000 / 60), loop=0)
plt.close(fig)
print(f"保存が完了しました:\n{gif_filepath}")

# 計算結果のサマリー (保存完了時点 = パルス終了時)
O_final = ozone_density_cm3 - ozone_grid
print(f"パルス終了時: 最小オゾン残存率 = {ozone_grid.min()/ozone_density_cm3:.4f}")
print(f"              最大 O 原子密度 = {O_final.max():.3e} cm^-3 "
      f"(うち O(1D) 約 {phi_O1D*O_final.max():.3e} cm^-3)")
for zz in (0.0, 0.3e-3, 1e-3, 3e-3, 10e-3):
    j = np.argmin(np.abs(z_rel - zz))
    print(f"  z = {zz*1e3:5.1f} mm: 軸上の O 原子密度 = {O_final[i_axis, j]:.3e} cm^-3 "
          f"(オゾン残存率 {ozone_grid[i_axis, j]/ozone_density_cm3:.3f}), ビーム半径 {w_y_1d[j]*1e6:.1f} µm")
