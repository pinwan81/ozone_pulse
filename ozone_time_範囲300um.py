import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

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
dy = 0.05e-6    # y方向: 0.05 μm (50 nm)
dz = 1.0e-6     # z方向: 1.0 μm
dz_cm = dz * 100.0

# y 範囲: z=±300 µm でのビーム半径 (約 9.4 µm) の裾が切れないよう ±15 µm に拡大
y_half = 15e-6
y = np.arange(-y_half, y_half + dy / 2, dy)
z_rel = np.arange(-300e-6, 300e-6 + dz / 2, dz)

Z_rel, Y = np.meshgrid(z_rel, y)
w_y_2d = w0y * np.sqrt(1 + (Z_rel / x_R2y)**2)

# シリンドリカルレンズによる強度分布ベース（オゾン吸収なし）[W/cm^2]
I_zy_base = I_peak_absolute * (w0y / w_y_2d) * np.exp(-2 * (Y / w_y_2d)**2) * intensity_scale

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

    各セルには「そのセルの入口」までの光学的厚さを適用する
    (元コードの「現在セルの強度で分解 → 次セルへ減衰」と同じ離散化)。
    y 一定の線に沿って積分する近似 (近軸近似: 集光角 ~0.03 rad なので妥当)。
    """
    optical_depth = sigma_abs * dz_cm * (np.cumsum(ozone, axis=1) - ozone)
    return I_zy_base * I_t_factor * np.exp(-optical_depth)


# アニメーション用フレーム (300コマ)
num_animation_frames = 300
frame_indices = np.linspace(0, len(t_steps) - 1, num_animation_frames, dtype=int)
t_frames = t_steps[frame_indices]

# ---------------------------------------------------------
# 3. シミュレーション状態
# ---------------------------------------------------------
ozone_grid = np.full_like(Z_rel, ozone_density_cm3)
sim_step = 0   # ozone_grid が t_steps[sim_step] 時点の状態であることを示す


def reset_simulation():
    global sim_step
    ozone_grid[...] = ozone_density_cm3
    sim_step = 0


def advance_to(target_step):
    """[修正3][修正4] t_steps[sim_step] から t_steps[target_step] まで全ステップを積分。"""
    global sim_step
    while sim_step < target_step:
        t_mid = t_steps[sim_step] + 0.5 * dt          # 中点の強度を使用
        I_now = local_intensity(ozone_grid, temporal_profile(t_mid))
        ozone_grid[...] *= np.exp(-B_eff * I_now * dt)  # 解析解で更新
        sim_step += 1


# ---------------------------------------------------------
# 4. 4画面構成（レーザー強度 / オゾン濃度 / O原子濃度 / 時間波形）の構築
# ---------------------------------------------------------
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(26, 5))
extent = [z_rel[0] * 1e6, z_rel[-1] * 1e6, y[0] * 1e6, y[-1] * 1e6]

t_initial = t_frames[0]
I_t_initial = temporal_profile(t_initial)

im1 = ax1.imshow(
    local_intensity(ozone_grid, I_t_initial),
    extent=extent, origin='lower', aspect='auto', cmap='inferno',
    vmin=0.0, vmax=I_zy_base.max(),
)
ax1.plot(z_rel * 1e6, w_y_2d[len(y)//2, :] * 1e6, color='white', linestyle='--', linewidth=1.2, label='Beam Radius $w_y(z)$')
ax1.plot(z_rel * 1e6, -w_y_2d[len(y)//2, :] * 1e6, color='white', linestyle='--', linewidth=1.2)
ax1.set_xlabel(r'Propagation Distance $\Delta z$ [μm]', fontsize=11)
ax1.set_ylabel(r'Vertical Position $y$ [μm]', fontsize=11)
ax1.set_title(f'Laser Intensity (Cylindrical) | Time: {t_initial*1e9:+.3f} ns', fontsize=12)
ax1.legend(loc='upper right', fontsize=8)
ax1.grid(True, alpha=0.3)
fig.colorbar(im1, ax=ax1, label=r'Intensity [W/cm$^2$]')

# 焦点では完全に分解されうるので下限は 0
im2 = ax2.imshow(
    ozone_grid, extent=extent, origin='lower', aspect='auto', cmap='Blues',
    vmin=0.0, vmax=ozone_density_cm3,
)
ax2.set_xlabel(r'Propagation Distance $\Delta z$ [μm]', fontsize=11)
ax2.set_ylabel(r'Vertical Position $y$ [μm]', fontsize=11)
ax2.set_title(r'Ozone Concentration [$O_3$]', fontsize=12)
ax2.grid(True, alpha=0.3)
fig.colorbar(im2, ax=ax2, label=r'Ozone Density [cm$^{-3}$]')

# [追加] O 原子 (O(1D)+O(3P)) 数密度: 分解した O3 1 分子につき O 原子 1 個
#   12 ns の範囲では O + O2 + M -> O3 等の再結合 (µs オーダー) は無視できる
im3 = ax3.imshow(
    ozone_density_cm3 - ozone_grid, extent=extent, origin='lower', aspect='auto', cmap='Greens',
    vmin=0.0, vmax=ozone_density_cm3,
)
ax3.set_xlabel(r'Propagation Distance $\Delta z$ [μm]', fontsize=11)
ax3.set_ylabel(r'Vertical Position $y$ [μm]', fontsize=11)
ax3.set_title(r'Oxygen Atom Density [O] (O($^1$D)+O($^3$P))', fontsize=12)
ax3.grid(True, alpha=0.3)
fig.colorbar(im3, ax=ax3, label=r'O Density [cm$^{-3}$]')

# 時間波形
t_ns = t_steps * 1e9
ax4.plot(t_ns, temporal_profile(t_steps), color='crimson', linewidth=2, label='Pulse Profile')
time_line = ax4.axvline(t_initial * 1e9, color='cyan', linestyle='-', linewidth=1.5)
time_dot, = ax4.plot([t_initial * 1e9], [I_t_initial], marker='o', color='cyan', markersize=8)
ax4.set_xlabel('Time $t$ [ns]', fontsize=11)
ax4.set_ylabel('Normalized Intensity', color='crimson', fontsize=11)
ax4.set_title('Temporal Pulse Profile', fontsize=12)
ax4.set_ylim(-0.05, 1.1)
ax4.grid(True, alpha=0.3)

plt.tight_layout()


# ---------------------------------------------------------
# 5. アニメーション更新関数
# ---------------------------------------------------------
def update(anim_idx):
    global_idx = frame_indices[anim_idx]

    # 先頭フレーム (保存開始時・ループ再生時) で状態を初期化
    if anim_idx == 0 or global_idx < sim_step:
        reset_simulation()

    advance_to(global_idx)

    t_sec = t_steps[global_idx]
    I_t_factor = temporal_profile(t_sec)

    im1.set_array(local_intensity(ozone_grid, I_t_factor))
    ax1.set_title(f'Laser Intensity (Cylindrical) | Time: {t_sec*1e9:+.3f} ns', fontsize=12)
    im2.set_array(ozone_grid)
    im3.set_array(ozone_density_cm3 - ozone_grid)

    t_val_ns = t_sec * 1e9
    time_line.set_xdata([t_val_ns, t_val_ns])
    time_dot.set_data([t_val_ns], [I_t_factor])

    return [im1, im2, im3, time_line, time_dot]


ani = animation.FuncAnimation(fig, update, frames=len(t_frames), interval=16, blit=False)

# ---------------------------------------------------------
# 6. 保存と実行
# ---------------------------------------------------------
output_dir = os.path.dirname(os.path.abspath(__file__))
gif_filepath = os.path.join(output_dir, "laser_ozone_cylindrical_simulation_300uJ_範囲300um.gif")

print(f"B_eff = {B_eff:.3f} cm^2/J,  ピーク強度 = {I_peak_absolute*intensity_scale:.3e} W/cm^2")
print("シリンドリカルレンズ系を反映したオゾン分解・レーザー減衰シミュレーションGIFを生成中...")
ani.save(gif_filepath, writer='pillow', fps=60)
print(f"保存が完了しました:\n{gif_filepath}")

# 計算結果のサマリー (保存完了時点 = パルス終了時)
O_final = ozone_density_cm3 - ozone_grid
print(f"パルス終了時: 最小オゾン残存率 = {ozone_grid.min()/ozone_density_cm3:.4f}")
print(f"              最大 O 原子密度 = {O_final.max():.3e} cm^-3 "
      f"(うち O(1D) 約 {phi_O1D*O_final.max():.3e} cm^-3)")
print(f"              領域出口での軸上透過率 = "
      f"{local_intensity(ozone_grid, 1.0)[len(y)//2, -1] / I_zy_base[len(y)//2, -1]:.4f}")

plt.show()
