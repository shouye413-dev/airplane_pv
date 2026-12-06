"""OpenGL 3D 渲染器（moderngl）。

离屏渲染到 MSAA FBO，再解析到普通 FBO，回读成 numpy BGR 图像交给 OpenCV
叠 HUD。这样 3D 用 GPU、2D 用 cv2，两边各取所长。

光照模型：单方向光（从相机上方偏左打来）+ 半球环境光 + 边缘光（Fresnel），
全部在片元着色器里算，不需要任何贴图。
"""

from __future__ import annotations

import math

import cv2
import moderngl
import numpy as np

from ..config import DESIGN_H, DESIGN_W, PALETTE
from . import math3d
from .mesh import MeshData

VERT = """
#version 330

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;

in vec3 in_pos;
in vec3 in_normal;

out vec3 v_world;
out vec3 v_normal;
out vec3 v_local;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world = world.xyz;
    v_normal = u_normal_mat * in_normal;
    v_local = in_pos;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FRAG = """
#version 330

uniform vec3 u_light_dir;      // 指向光源的方向（世界空间，已归一化）
uniform vec3 u_light_color;
uniform vec3 u_base_color;
uniform vec3 u_rim_color;
uniform vec3 u_emissive;
uniform vec3 u_cam_pos;
uniform float u_rim_power;
uniform float u_specular;
uniform float u_ambient;
uniform float u_alpha;
uniform float u_flash;         // 受击白闪 0..1
uniform float u_fog_density;
uniform vec3 u_fog_color;

in vec3 v_world;
in vec3 v_normal;
in vec3 v_local;

out vec4 f_color;

void main() {
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) n = -n;          // 双面光照：关闭剔除后背面也要正确受光

    vec3 view_dir = normalize(u_cam_pos - v_world);
    float ndl = max(dot(n, u_light_dir), 0.0);

    // 半球环境光：上方偏冷、下方偏暗
    float hemi = 0.5 + 0.5 * n.y;
    vec3 ambient = u_base_color * u_ambient * (0.55 + 0.45 * hemi);

    vec3 diffuse = u_base_color * u_light_color * ndl;

    // 补光：主光反方向的低角度填充光。只有主光时背光面只剩环境光，
    // 硬边棱面全部塌成一片黑，整块装甲读成剪影——棱面要"看得见"，
    // 就得让背光面也有方向性的明暗差。系数 0.42：够出层次，不抢主光。
    vec3 fill_dir = normalize(vec3(-u_light_dir.x,
                                   u_light_dir.y * 0.30 + 0.18,
                                   -u_light_dir.z));
    float ndf = max(dot(n, fill_dir), 0.0);
    vec3 fill = u_base_color * u_light_color * ndf * 0.42;

    // 边缘光：掠射角越强越亮，勾出轮廓
    float fres = pow(1.0 - max(dot(n, view_dir), 0.0), u_rim_power);
    vec3 rim = u_rim_color * fres;

    // 高光（Blinn-Phong）：20 次方是宽高光，翼面这种大面积平面才扫得出
    // 一道渐变；48 次方只在一个点冒亮斑，看上去像没上高光。
    vec3 half_v = normalize(u_light_dir + view_dir);
    float ndh = max(dot(n, half_v), 0.0);
    float spec = pow(ndh, 20.0) * u_specular;
    // 再加一层极宽的低强度光泽（3 次方），把整个受光面提一点，
    // 让相邻棱面之间的差值变大——装甲分块的"体积"就是这么读出来的。
    float sheen = pow(ndh, 3.0) * u_specular * 0.16;
    vec3 specular = u_light_color * (spec + sheen);

    vec3 color = ambient + diffuse + fill + rim + specular + u_emissive;
    color = mix(color, vec3(1.0), u_flash);

    // 深度雾：远处融进背景色，让生成/消失不突兀
    float dist = length(u_cam_pos - v_world);
    float fog = 1.0 - exp(-u_fog_density * dist * dist);
    color = mix(color, u_fog_color, clamp(fog, 0.0, 1.0));

    f_color = vec4(color, u_alpha);
}
"""

# 无光照的纯色/渐变（星空背景、粒子、光晕）
FLAT_VERT = """
#version 330

uniform mat4 u_mvp;
uniform float u_size;
uniform float u_point_scale;

in vec3 in_pos;
in float in_size;

out float v_size;
out float v_fade;

void main() {
    vec4 clip = u_mvp * vec4(in_pos, 1.0);
    gl_Position = clip;
    v_size = in_size;
    v_fade = clamp(clip.w / 40.0, 0.0, 1.0);
    gl_PointSize = max(1.0, in_size * u_point_scale / max(clip.w, 0.1));
}
"""

FLAT_FRAG = """
#version 330

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_soft;      // >0 时做圆形软边（点精灵）

in float v_size;
in float v_fade;

out vec4 f_color;

void main() {
    float a = u_alpha * v_fade;
    if (u_soft > 0.0) {
        vec2 d = gl_PointCoord - vec2(0.5);
        float r = length(d) * 2.0;
        if (r > 1.0) discard;
        a *= pow(1.0 - r, u_soft);
    }
    f_color = vec4(u_color, a);
}
"""

# 全屏背景（星空渐变 + 星云噪声）
BG_VERT = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.9999, 1.0);
}
"""

BG_FRAG = """
#version 330

uniform vec2 u_res;
uniform float u_time;
uniform vec3 u_top;
uniform vec3 u_bottom;
uniform vec3 u_nebula_a;
uniform vec3 u_nebula_b;
uniform float u_dim;

in vec2 v_uv;
out vec4 f_color;

// 便宜的值噪声
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
        v += a * noise(p);
        p *= 2.03;
        a *= 0.5;
    }
    return v;
}

void main() {
    vec2 uv = v_uv;
    // 纵向渐变
    vec3 col = mix(u_bottom, u_top, smoothstep(0.0, 1.0, uv.y));

    // 星云：两层不同频率的 fbm，带缓慢漂移
    vec2 p = uv * vec2(2.6, 1.5) + vec2(u_time * 0.012, 0.0);
    float n1 = fbm(p * 1.7);
    float n2 = fbm(p * 3.3 + 5.0);
    float neb = smoothstep(0.42, 0.92, n1 * 0.65 + n2 * 0.35);
    col += u_nebula_a * neb * 0.55;
    col += u_nebula_b * smoothstep(0.62, 1.0, n2) * 0.30;

    // 中心微亮（朝向星云核心）
    float d = length((uv - vec2(0.5, 0.55)) * vec2(1.6, 1.0));
    col += u_nebula_a * 0.10 * (1.0 - smoothstep(0.0, 0.75, d));

    f_color = vec4(col * u_dim, 1.0);
}
"""

# 加法混合的辉光片（用于飞船引擎、护盾、激光）
GLOW_VERT = """
#version 330
uniform mat4 u_mvp;
uniform float u_size;
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert;
    gl_Position = u_mvp * vec4(in_vert * u_size, 0.0, 1.0);
}
"""

GLOW_FRAG = """
#version 330
uniform vec3 u_color;
uniform float u_alpha;
uniform float u_power;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float r = length(v_uv);
    if (r > 1.0) discard;
    float a = pow(1.0 - r, u_power) * u_alpha;
    // 加法混合用 SRC_ALPHA/ONE：src.rgb 会再乘一次 src.a。
    // 所以这里 alpha 直接给 1.0，让贡献恰好是 u_color*a（否则亮度被平方，辉光几乎看不见）。
    f_color = vec4(u_color * a, 1.0);
}
"""


# 加法混合的气流条带：世界空间线段，逐顶点透明度由头到尾衰减
STREAK_VERT = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in float in_alpha;
out float v_alpha;
void main() {
    v_alpha = in_alpha;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

STREAK_FRAG = """
#version 330
uniform vec3 u_color;
uniform float u_alpha;
in float v_alpha;
out vec4 f_color;
void main() {
    float a = v_alpha * u_alpha;
    // 与辉光同一套加法混合约定：贡献恰好是 u_color*a，alpha 输出 1.0
    f_color = vec4(u_color * a, 1.0);
}
"""



# 逐顶点颜色的连续条带：羽流用。一次 draw call 画完整条，
# 颜色沿年龄平滑插值——按色带分批画会在每个色带边界留下一道
# 亮度台阶，读成一串方块。
RIBBON_VERT = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec3 in_color;
in float in_alpha;
out vec3 v_color;
out float v_alpha;
void main() {
    v_color = in_color;
    v_alpha = in_alpha;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

RIBBON_FRAG = """
#version 330
uniform float u_alpha;
in vec3 v_color;
in float v_alpha;
out vec4 f_color;
void main() {
    float a = v_alpha * u_alpha;
    f_color = vec4(v_color * a, 1.0);
}
"""

# 远景巨行星：反照率来自启动时烘焙的等距圆柱贴图（见 planetbake.py）。
# 关键点是 in_pos 同时当"表面参数坐标"用：模型矩阵里的 rotate_y 就是自转，
# 表面花纹跟着模型走，不需要任何 uniform 时间。
PLANET_VERT = """
#version 330

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;

in vec3 in_pos;
in vec3 in_normal;

out vec3 v_local;
out vec3 v_world;
out vec3 v_normal;

void main() {
    // v_local 保持模型局部坐标：贴图钉在球体自身，球一转花纹就跟着走。
    // 若改成 mat3(u_model)*in_pos（世界坐标），花纹会被钉在世界空间，
    // 球转动时只是几何在转、花纹不动，屏幕上反而看不出自转。
    v_local = in_pos;
    v_world = (u_model * vec4(in_pos, 1.0)).xyz;
    v_normal = normalize(u_normal_mat * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

PLANET_FRAG = """
#version 330

uniform vec3 u_light_dir;
uniform vec3 u_planet_light;
uniform vec3 u_light_color;
uniform vec3 u_cam_pos;
uniform vec3 u_sky_color;
uniform vec3 u_rim_color;
uniform vec3 u_band_a;
uniform vec3 u_band_b;
uniform float u_gain;
uniform float u_ambient;
uniform float u_rim_power;
uniform float u_fog_density;
uniform vec3 u_fog_color;
uniform float u_alpha;
uniform sampler2D u_albedo;

in vec3 v_local;
in vec3 v_world;
in vec3 v_normal;

out vec4 f_color;

const float PI = 3.14159265359;

void main() {
    vec3 p = normalize(v_local);
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_cam_pos - v_world);

    // 球面 -> 等距圆柱 UV。必须逐片元算：如果在顶点着色器算再插值，
    // 跨过经度接缝的三角形里 u 会从 0.99 一路插值回 0.01，
    // 整条带子被反向采样，画面上就是一道锯齿状的错位条纹。
    vec2 uv = vec2(atan(p.z, p.x) / (2.0 * PI) + 0.5,
                   asin(clamp(p.y, -1.0, 1.0)) / PI + 0.5);

    // 接缝处 u 的导数会突然变成 ±1，mipmap 直接跳到最粗一级，
    // 留下一条糊掉的竖线。把 u 方向导数夹住，接缝就只剩一列像素的差别。
    vec2 duvdx = dFdx(uv);
    vec2 duvdy = dFdy(uv);
    duvdx.x = clamp(duvdx.x, -0.25, 0.25);
    duvdy.x = clamp(duvdy.x, -0.25, 0.25);

    // 反照率直接来自烘焙贴图：条带、细节、高层亮带全在里面，
    // 每帧只剩一次采样（远处走 mipmap）。
    vec3 base = textureGrad(u_albedo, uv, duvdx, duvdy).rgb;

    // 整体亮度对齐到调色板：贴图是"固有色"，band_a 是这颗星球的主色。
    // 用比值缩放而不是硬乘，暗带不会被压成纯黑。
    base *= u_band_a / max(max(u_band_a.r, u_band_a.g), u_band_a.b) * 1.55;
    base = mix(base, base * u_band_b / max(max(u_band_b.r, u_band_b.g), u_band_b.b), 0.10);

    float lat = p.y;

    // 一颗明显的涡旋风暴，给球面一个可辨识的地标。
    // 贴图里已经有细节，但风暴要随球面固定位置，所以留在着色器里按 p 算。
    vec3 storm_c = normalize(vec3(0.46, -0.24, 0.85));
    float storm_d = length(p - storm_c);
    float storm = 1.0 - smoothstep(0.0, 0.30, storm_d);
    base = mix(base, u_band_a * 1.30 + vec3(0.10, 0.05, 0.02), storm * 0.62);

    // 极区压暗
    float polar = smoothstep(0.62, 1.0, abs(lat));
    base = mix(base, base * 0.48, polar);

    // 光照：明暗交界线要硬，才像被恒星侧面照到的大球
    float ndl = dot(n, normalize(u_planet_light));
    // 下界从 -0.08 放宽到 -0.34：球心在屏幕外左下，可见的只是右上弧，
    // 若明暗交界卡在正中，能看见的大半是夜面，自转的花纹全压在暗部里
    // 读不出来。放宽之后受光面带进更多球面，转动的结构才有亮度。
    float lit = smoothstep(-0.34, 0.36, ndl);

    // 夜面不能是纯黑：大气的次生散射会在暗侧留一层冷蓝，
    // 完全没有的话球体轮廓读不出来，像天上破了个洞。
    vec3 night = u_rim_color * 0.11 + u_sky_color * 0.06;
    vec3 ambient = mix(night, base * u_ambient * 0.78, 0.72);
    vec3 color = (base * lit + ambient) * u_light_color;

    // 晨昏线附近的暖色散射
    float term = 1.0 - abs(smoothstep(-0.22, 0.28, ndl) * 2.0 - 1.0);
    color += u_light_color * base * term * 0.30;

    // 大气边缘：逆光侧最亮
    float fres = pow(1.0 - max(dot(n, view_dir), 0.0), u_rim_power);
    float rim_gain = 0.25 + 0.85 * smoothstep(-0.30, 0.60, ndl);
    color += u_rim_color * fres * rim_gain * 0.85;

    // 大气壳外扩：视线掠过球缘时给一圈薄雾
    color += u_sky_color * pow(fres, 1.6) * 0.55;

    // 和背景同一条深度雾，避免星球像贴纸浮在星云上
    float dist = length(u_cam_pos - v_world);
    float fog = 1.0 - exp(-u_fog_density * dist * dist);
    fog = clamp(fog * 0.55, 0.0, 1.0);
    color = mix(color, u_fog_color, fog);

    // 整体压暗：星球是背景地标，不该抢飞船和障碍的视觉权重
    color *= u_gain;

    f_color = vec4(color, u_alpha);
}
"""


RING_VERT = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_local;
out vec3 v_world;
out vec3 v_normal;
void main() {
    v_local = in_pos;
    v_world = (u_model * vec4(in_pos, 1.0)).xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

RING_FRAG = """
#version 330
uniform vec3 u_color_a;
uniform vec3 u_color_b;
uniform vec3 u_cam_pos;
uniform vec3 u_light_dir;      // 指向太阳的单位向量（行星专用）
uniform vec3 u_planet_center;  // 世界坐标，用来算环上的球影
uniform float u_planet_radius;
uniform float u_inner;
uniform float u_outer;
uniform float u_alpha;
uniform float u_gain;
uniform float u_fog_density;
uniform vec3 u_fog_color;
in vec3 v_local;
in vec3 v_world;
in vec3 v_normal;
out vec4 f_color;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    float r = length(v_local.xz);
    float ang = atan(v_local.z, v_local.x);

    // 内外缘软化。外缘软得更多，环不该有硬边。
    float mask = smoothstep(u_inner, u_inner + 0.06, r)
               * (1.0 - smoothstep(u_outer - 0.30, u_outer, r));
    if (mask <= 0.001) discard;

    // 环带结构：沿半径拉长的噪声，加上一道卡西尼缝
    float band = noise(vec2(r * 26.0, ang * 2.2));
    float band2 = noise(vec2(r * 64.0, ang * 4.6));
    float gaps = mix(band, band2, 0.42);
    float cassini = 1.0 - 0.85 * (1.0 - smoothstep(0.0, 0.045, abs(r - (u_inner + (u_outer - u_inner) * 0.56))));
    float density = mix(0.35, 1.0, gaps) * cassini;

    vec3 base = mix(u_color_b, u_color_a, density);

    // 环是薄片：亮度取决于阳光与环面的夹角。侧照时环几乎消失，这是对的。
    vec3 n = normalize(v_normal);
    float sun_graze = abs(dot(n, u_light_dir));
    float lit = 0.22 + 0.78 * smoothstep(0.02, 0.55, sun_graze);

    // 球影：从环上一点朝太阳看，视线若穿过行星本体就在影子里
    vec3 to_sun = u_light_dir;
    vec3 oc = u_planet_center - v_world;
    float t = dot(oc, to_sun);
    float shadow = 0.0;
    if (t > 0.0) {
        float d = length(oc - to_sun * t);
        shadow = 1.0 - smoothstep(u_planet_radius * 0.90, u_planet_radius * 1.10, d);
    }
    lit *= 1.0 - 0.86 * shadow;

    // 逆光散射：视线贴着环面看时，颗粒边缘透光
    vec3 view_dir = normalize(u_cam_pos - v_world);
    float back = pow(1.0 - abs(dot(n, view_dir)), 2.2);
    vec3 color = base * lit + u_color_a * back * 0.42 * (1.0 - shadow);

    float dist = length(u_cam_pos - v_world);
    float fog = clamp((1.0 - exp(-u_fog_density * dist * dist)) * 0.55, 0.0, 1.0);
    color = mix(color, u_fog_color, fog);

    color *= u_gain;
    float a = mask * density * u_alpha;
    f_color = vec4(color * a, a);
}
"""


def bgr_to_rgb01(color) -> tuple[float, float, float]:
    """调色板是 BGR 0..255，着色器要 RGB 0..1。"""
    b, g, r = color[0], color[1], color[2]
    return (r / 255.0, g / 255.0, b / 255.0)


class GLProgram:
    """对 moderngl.Program 的薄包装，缓存 uniform 名。"""

    __slots__ = ("prog",)

    def __init__(self, ctx: moderngl.Context, vert: str, frag: str) -> None:
        self.prog = ctx.program(vertex_shader=vert, fragment_shader=frag)

    def __getitem__(self, name: str):
        return self.prog[name]

    def set(self, name: str, value) -> None:
        """安全地设置 uniform（不存在则忽略，避免不同 GPU 的优化差异报错）。

        矩阵约定：numpy 按 C 顺序 .tobytes() 是**行主序**，而 OpenGL
        （glUniformMatrix*fv）要求**列主序**。moderngl 的 .write() 原样拷贝字节、
        不做转置，所以矩阵必须先 .T 再取字节。单位矩阵/缩放等对称矩阵看不出差别，
        只有含平移或旋转的矩阵才会暴露问题。
        """
        try:
            u = self.prog[name]
        except KeyError:
            return
        if isinstance(value, np.ndarray) and value.ndim == 2:
            # 2D 数组一律当矩阵：转置成列主序再上传
            u.write(np.ascontiguousarray(value.T, dtype="f4").tobytes())
        elif isinstance(value, np.ndarray):
            u.write(np.ascontiguousarray(value, dtype="f4").tobytes())
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            u.value = tuple(float(v) for v in value)
        else:
            u.value = value


class Mesh3D:
    """GPU 侧网格：VAO + VBO + IBO。"""

    __slots__ = ("vao", "vbo", "ibo", "index_count", "tri_count")

    def __init__(self, ctx: moderngl.Context, data: MeshData, prog: moderngl.Program) -> None:
        n = data.vertex_count
        inter = np.empty((n, 6), dtype="f4")
        inter[:, 0:3] = data.positions
        inter[:, 3:6] = data.normals
        self.vbo = ctx.buffer(inter.tobytes())
        self.ibo = ctx.buffer(data.indices.tobytes())
        self.vao = ctx.vertex_array(
            prog,
            [(self.vbo, "3f 3f", "in_pos", "in_normal")],
            self.ibo,
        )
        self.index_count = data.index_count
        self.tri_count = data.tri_count

    def render(self) -> None:
        self.vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        self.vao.release()
        self.vbo.release()
        self.ibo.release()


class Renderer3D:
    """离屏 3D 渲染器：`render()` 返回 BGR uint8 图像。"""

    def __init__(self, width: int = DESIGN_W, height: int = DESIGN_H, samples: int = 4) -> None:
        self.width = width
        self.height = height
        self.samples = max(0, samples)

        # backend=None 走默认（Windows 上是 WGL），已验证可用
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        # 不剔除：所有网格都做双面光照，省掉一整类绕序 bug
        self.ctx.disable(moderngl.CULL_FACE)

        self.prog_lit = GLProgram(self.ctx, VERT, FRAG)
        self.prog_flat = GLProgram(self.ctx, FLAT_VERT, FLAT_FRAG)
        self.prog_bg = GLProgram(self.ctx, BG_VERT, BG_FRAG)
        self.prog_glow = GLProgram(self.ctx, GLOW_VERT, GLOW_FRAG)
        self.prog_streak = GLProgram(self.ctx, STREAK_VERT, STREAK_FRAG)
        self.prog_planet = GLProgram(self.ctx, PLANET_VERT, PLANET_FRAG)
        self.prog_ring = GLProgram(self.ctx, RING_VERT, RING_FRAG)

        # --- 帧缓冲 ---
        if self.samples > 1:
            color_rb = self.ctx.renderbuffer((width, height), 4, samples=self.samples)
            depth_rb = self.ctx.depth_renderbuffer((width, height), samples=self.samples)
            self.fbo_msaa = self.ctx.framebuffer(color_attachments=[color_rb], depth_attachment=depth_rb)
            self.fbo_resolve = self.ctx.framebuffer(
                color_attachments=[self.ctx.renderbuffer((width, height), 4)],
                depth_attachment=self.ctx.depth_renderbuffer((width, height)),
            )
        else:
            self.fbo_msaa = None
            self.fbo_resolve = self.ctx.framebuffer(
                color_attachments=[self.ctx.renderbuffer((width, height), 4)],
                depth_attachment=self.ctx.depth_renderbuffer((width, height)),
            )
        self.fbo = self.fbo_msaa or self.fbo_resolve

        # --- 全屏四边形（背景）---
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.quad_buf = self.ctx.buffer(quad.tobytes())
        self.quad_vao = self.ctx.vertex_array(self.prog_bg.prog, [(self.quad_buf, "2f", "in_vert")])

        # --- 辉光片 ---
        self.glow_vao = self.ctx.vertex_array(self.prog_glow.prog, [(self.quad_buf, "2f", "in_vert")])

        # --- 点精灵（星空）---
        self.star_buf = self.ctx.buffer(reserve=4 * 8 * 6000)
        self.star_vao = self.ctx.vertex_array(
            self.prog_flat.prog, [(self.star_buf, "3f 1f", "in_pos", "in_size")]
        )

        # --- 气流条带（线段，逐顶点透明度）---
        self.streak_buf = self.ctx.buffer(reserve=4 * 8 * 9000)
        # 连续条带（尾气羽流）专用：每点 2 顶点，逐点宽度/亮度，
        # 相邻点共享顶点所以不会有段与段之间的缝。
        self.prog_ribbon = GLProgram(self.ctx, RIBBON_VERT, RIBBON_FRAG)
        self.ribbon_buf = self.ctx.buffer(reserve=4 * 7 * 4000)
        self.ribbon_vao = self.ctx.vertex_array(
            self.prog_ribbon.prog,
            [(self.ribbon_buf, "3f 3f 1f", "in_pos", "in_color", "in_alpha")])
        self.streak_vao = self.ctx.vertex_array(
            self.prog_streak.prog, [(self.streak_buf, "3f 1f", "in_pos", "in_alpha")]
        )

        self._read_buffer = np.empty((height, width, 3), dtype=np.uint8)
        self._frame_rgb = np.empty((height, width, 3), dtype=np.uint8)

        # moderngl 的 blend_func 只可写不可读，所以自己记当前混合模式
        self._additive = False

        self.stats = {"draws": 0, "tris": 0}

        # set_lighting 会把这几项缓存下来给行星着色器复用
        self._light_dir = (0.42, 0.72, 0.55)
        self._light_color = (1.0, 0.97, 0.92)
        self._cam_pos = (0.0, 0.0, 0.0)
        self._ambient = 0.30
        self._fog_density = 0.00022
        self._fog_color = bgr_to_rgb01(PALETTE["space_hi"])

    # ---------------------------------------------------------------- 混合
    def _set_additive(self, on: bool) -> None:
        if self._additive == on:
            return
        self._additive = on
        if on:
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        else:
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    # ---------------------------------------------------------------- 状态
    def begin_frame(self, time_s: float, dim: float = 1.0) -> None:
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.02, 0.01, 0.03, 1.0, depth=1.0)
        self.stats["draws"] = 0
        self.stats["tris"] = 0
        self._draw_background(time_s, dim)

    def end_frame(self) -> np.ndarray:
        """解析 MSAA 并回读成 BGR 图像。"""
        if self.fbo_msaa is not None:
            self.ctx.copy_framebuffer(self.fbo_resolve, self.fbo_msaa)
        raw = self.fbo_resolve.read(components=3, alignment=1)
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        # 回读是自下而上的，需要翻转成图像坐标；同时 RGB → BGR。
        # 别用 np.ascontiguousarray(rgb[::-1, :, ::-1])——那是一次纯 Python 层的
        # 负步长拷贝，实测 5.5ms；cvtColor 写进 dst 再原地 flip 只要 0.12ms。
        bgr = np.empty_like(rgb)
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR, dst=bgr)
        return cv2.flip(bgr, 0, bgr)

    # ---------------------------------------------------------------- 背景
    def _draw_background(self, time_s: float, dim: float = 1.0) -> None:
        self.ctx.disable(moderngl.DEPTH_TEST)
        p = self.prog_bg
        p.set("u_dim", float(dim))
        p.set("u_res", (float(self.width), float(self.height)))
        p.set("u_time", float(time_s))
        p.set("u_top", bgr_to_rgb01(PALETTE["space_hi"]))
        p.set("u_bottom", bgr_to_rgb01(PALETTE["space"]))
        p.set("u_nebula_a", bgr_to_rgb01(PALETTE["nebula_a"]))
        p.set("u_nebula_b", bgr_to_rgb01(PALETTE["nebula_c"]))
        self.quad_vao.render(moderngl.TRIANGLE_STRIP)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.stats["draws"] += 1

    # ---------------------------------------------------------------- 光照
    def set_lighting(
        self,
        cam_pos,
        light_dir=(0.42, 0.72, 0.55),
        light_color=(1.0, 0.97, 0.92),
        ambient: float = 0.30,
        fog_density: float = 0.00022,
        fog_color=None,
    ) -> None:
        """每帧设置一次全局光照参数（所有 draw 共用）。"""
        p = self.prog_lit
        ld = math3d.normalize(np.asarray(light_dir, dtype=np.float64))
        p.set("u_light_dir", (float(ld[0]), float(ld[1]), float(ld[2])))
        p.set("u_light_color", tuple(float(c) for c in light_color))
        p.set("u_cam_pos", (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
        p.set("u_ambient", float(ambient))
        p.set("u_fog_density", float(fog_density))
        fc = fog_color if fog_color is not None else bgr_to_rgb01(PALETTE["space_hi"])
        p.set("u_fog_color", tuple(float(c) for c in fc))
        # 缓存一份，行星着色器用同一套光照
        self._light_dir = (float(ld[0]), float(ld[1]), float(ld[2]))
        self._light_color = tuple(float(c) for c in light_color)
        self._cam_pos = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        self._ambient = float(ambient)
        self._fog_density = float(fog_density)
        self._fog_color = tuple(float(c) for c in fc)

    def draw_mesh(
        self,
        mesh: Mesh3D,
        model: np.ndarray,
        view_proj: np.ndarray,
        color,
        emissive=(0.0, 0.0, 0.0),
        rim=None,
        rim_power: float = 2.6,
        specular: float = 0.55,
        alpha: float = 1.0,
        flash: float = 0.0,
    ) -> None:
        """绘制一个带光照的网格。color/emissive/rim 都是 RGB 0..1。"""
        p = self.prog_lit
        p.set("u_model", model)
        p.set("u_mvp", view_proj @ model)
        p.set("u_normal_mat", math3d.normal_matrix(model))
        p.set("u_base_color", tuple(float(c) for c in color))
        p.set("u_emissive", tuple(float(c) for c in emissive))
        p.set("u_rim_color", tuple(float(c) for c in (rim if rim is not None else color)))
        p.set("u_rim_power", float(rim_power))
        p.set("u_specular", float(specular))
        p.set("u_alpha", float(alpha))
        p.set("u_flash", float(flash))
        mesh.render()
        self.stats["draws"] += 1
        self.stats["tris"] += mesh.tri_count

    # ---------------------------------------------------------------- 加法辉光
    def draw_glow(self, model: np.ndarray, view_proj: np.ndarray, color, alpha: float,
                  power: float = 2.2) -> None:
        """在世界空间画一个面向相机平面的圆形辉光（加法混合）。"""
        p = self.prog_glow
        p.set("u_mvp", view_proj @ model)
        # 辉光片的几何是 ±1 的 NDC 方块，尺寸已经烘进 model 的 scale，
        # 这里必须显式置 1.0；漏掉会让四边形退化成零尺寸而完全不可见。
        p.set("u_size", 1.0)
        p.set("u_color", tuple(float(c) for c in color))
        p.set("u_alpha", float(alpha))
        p.set("u_power", float(power))
        self._set_additive(True)
        self.glow_vao.render(moderngl.TRIANGLE_STRIP)
        self._set_additive(False)
        self.stats["draws"] += 1

    # ---------------------------------------------------------------- 点精灵
    def draw_points(self, positions: np.ndarray, sizes: np.ndarray, view_proj: np.ndarray,
                    color, alpha: float = 1.0, soft: float = 0.0,
                    point_scale: float = 320.0) -> None:
        """点精灵（星空、粒子）。positions 为 (N,3)，sizes 为 (N,)。"""
        n = positions.shape[0]
        if n == 0:
            return
        inter = np.empty((n, 4), dtype="f4")
        inter[:, 0:3] = positions
        inter[:, 3] = sizes
        self.star_buf.write(inter.tobytes())
        p = self.prog_flat
        p.set("u_mvp", view_proj)
        p.set("u_color", tuple(float(c) for c in color))
        p.set("u_alpha", float(alpha))
        p.set("u_soft", float(soft))
        p.set("u_point_scale", float(point_scale))
        if soft > 0.0:
            self._set_additive(True)
        self.star_vao.render(moderngl.POINTS, vertices=n)
        if soft > 0.0:
            self._set_additive(False)
        self.stats["draws"] += 1

    # ---------------------------------------------------------------- 气流条带
    def draw_streaks(self, segments: np.ndarray, view_proj: np.ndarray,
                     color, alpha: float = 1.0,
                     alphas: np.ndarray | None = None,
                     width: float = 0.030) -> None:
        """世界空间气流条带，加法混合。

        ``segments`` 形状 (N,2,3)：``[:,0]`` 是头（亮端），``[:,1]`` 是尾。
        每条线展开成一个面向相机的四边形（宽 ``width`` 世界单位），
        比 ``GL_LINES`` 的 1px 线宽有实感——1px 的线在 720p 下读成噪点。

        ``alphas`` (N,2) 逐段指定两端亮度；默认头 1.0、尾 0.0。
        """
        if segments is None:
            return
        n = int(segments.shape[0])
        if n == 0:
            return
        # streak_buf 按 9000 个顶点预留，每段 6 个顶点（两个三角形）
        cap = (4 * 8 * 9000) // (6 * 16)
        if n > cap:
            segments = segments[:cap]
            if alphas is not None:
                alphas = alphas[:cap]
            n = cap

        head = segments[:, 0, :]
        tail = segments[:, 1, :]
        d = tail - head
        # 侧向量 = 线方向 × 视线方向。视线取 -Z（相机在 +Z 看向 -Z）。
        # 纯 Z 方向的线段（气流最常见的形态）与视线平行，叉乘退化为零，
        # 四边形宽度会变成 0、整条气流消失——此时换一条轴重算。
        vd = np.array([0.0, 0.0, -1.0], dtype="f4")
        side = np.cross(d, vd).astype("f4")
        norm = np.sqrt(np.einsum("ij,ij->i", side, side))
        degenerate = norm < 1e-5
        if bool(degenerate.any()):
            alt = np.cross(d[degenerate], np.array([1.0, 0.0, 0.0], dtype="f4"))
            side[degenerate] = alt.astype("f4")
            norm[degenerate] = np.sqrt(np.einsum("ij,ij->i", alt, alt))
        norm = np.where(norm < 1e-6, 1.0, norm)
        side *= (width / norm)[:, None]

        a_head = np.full(n, 1.0, dtype="f4") if alphas is None else alphas[:, 0]
        a_tail = np.zeros(n, dtype="f4") if alphas is None else alphas[:, 1]

        # 每条带 6 个顶点：h+ h- t- / h+ t- t+
        v = np.empty((n * 6, 4), dtype="f4")
        v[0::6, 0:3] = head + side
        v[1::6, 0:3] = head - side
        v[2::6, 0:3] = tail - side
        v[3::6, 0:3] = head + side
        v[4::6, 0:3] = tail - side
        v[5::6, 0:3] = tail + side
        v[0::6, 3] = a_head
        v[1::6, 3] = a_head
        v[2::6, 3] = a_tail
        v[3::6, 3] = a_head
        v[4::6, 3] = a_tail
        v[5::6, 3] = a_tail

        self.streak_buf.write(v.tobytes())
        p = self.prog_streak
        p.set("u_mvp", view_proj)
        p.set("u_color", tuple(float(c) for c in color))
        p.set("u_alpha", float(alpha))
        self._set_additive(True)
        self.streak_vao.render(moderngl.TRIANGLES, vertices=n * 6)
        self._set_additive(False)
        self.stats["draws"] += 1

    def draw_ribbon(self, points: np.ndarray, view_proj: np.ndarray,
                    colors, widths: np.ndarray, alphas: np.ndarray,
                    alpha: float = 1.0) -> None:
        """连续条带：``points`` (N,3) 世界坐标，逐点颜色/宽度/亮度。

        和 :meth:`draw_streaks` 的区别有两点，都是实测踩出来的：

        1. **相邻点共享顶点**。draw_streaks 每段一个独立四边形、切线各算
           各的，羽流读成一串首尾错开的小方块。
        2. **逐顶点颜色**。色带如果是分批画的，每批交界处亮度必然跳一下，
           整条羽流像竹节。这里一次 draw call 画完，颜色在着色器里插值。

        ``colors`` 可以是 (3,) 或 (N,3)。
        """
        if points is None:
            return
        n = int(points.shape[0])
        if n < 2:
            return
        cap = 2000
        if n > cap:
            points = points[:cap]
            widths = widths[:cap]
            alphas = alphas[:cap]
            n = cap

        pts = np.ascontiguousarray(points, dtype="f4")
        # 逐点切线：中间点中心差分，端点单侧差分。相邻两点算出的侧向量
        # 才不会突变，条带边缘是平滑曲线而不是锯齿。
        d = np.empty((n, 3), dtype="f4")
        d[1:-1] = pts[2:] - pts[:-2]
        d[0] = pts[1] - pts[0]
        d[-1] = pts[-1] - pts[-2]

        # 侧向量只取切线的**横向分量**，在 XY 平面转 90°。
        #
        # 不能用 cross(d, 视轴)：羽流基本沿 +Z 直冲相机，切线几乎平行于
        # 视轴，叉积长度趋零、方向由亚像素级的 dx/dy 决定——相邻点随机
        # 翻转，三角形条带拧成蝴蝶结，屏幕上就是错开的方块。
        # 横向分量变化缓慢，转 90° 后侧向量连续，条带才是一根管子。
        tx = d[:, 0].astype("f8")
        ty = d[:, 1].astype("f8")
        mag = np.sqrt(tx * tx + ty * ty)
        degenerate = mag < 1e-4
        if bool(degenerate.any()):
            # 近乎笔直时用整条带的平均横向方向兜底。逐点兜底会让
            # 侧向量在相邻点之间来回翻。
            ax = float(pts[-1][0] - pts[0][0])
            ay = float(pts[-1][1] - pts[0][1])
            am = float(np.hypot(ax, ay))
            if am > 1e-6:
                tx[degenerate] = -ay / am
                ty[degenerate] = ax / am
            else:
                tx[degenerate] = 0.0
                ty[degenerate] = 1.0
            mag[degenerate] = 1.0

        side = np.empty((n, 3), dtype="f4")
        side[:, 0] = (-ty / mag).astype("f4")
        side[:, 1] = (tx / mag).astype("f4")
        side[:, 2] = 0.0

        # 法向方向用**展开后的角度**算，不用逐点符号翻转。
        #
        # 横向切线在摆动到极值时会掉头，直接算出的法向跟着翻 180°。
        # 逐点翻符号试过——虽然方向"连续"了，但翻的那一点两侧顶点互换，
        # 三角形条带在那里拧成蝴蝶结，加法混合下重叠成一亮条，
        # 屏幕上就是每隔几像素一道竖缝（实测正是这个）。
        # 角度解缠（unwrap）让法向真正平滑旋转，几何上也才是对的。
        theta = np.arctan2(ty, tx)
        theta = np.unwrap(theta)
        nx = -np.sin(theta)
        ny = np.cos(theta)
        side[:, 0] = nx.astype("f4")
        side[:, 1] = ny.astype("f4")
        side[:, 2] = 0.0

        side *= np.asarray(widths, dtype="f4")[:, None]

        col = np.asarray(colors, dtype="f4")
        if col.ndim == 1:
            col = np.repeat(col[None, :], n, axis=0)
        al = np.asarray(alphas, dtype="f4")

        v = np.empty((n * 2, 7), dtype="f4")
        v[0::2, 0:3] = pts + side
        v[1::2, 0:3] = pts - side
        v[0::2, 3:6] = col
        v[1::2, 3:6] = col
        v[0::2, 6] = al
        v[1::2, 6] = al

        self.ribbon_buf.write(v.tobytes())
        p = self.prog_ribbon
        p.set("u_mvp", view_proj)
        p.set("u_alpha", float(alpha))
        self._set_additive(True)
        self.ribbon_vao.render(moderngl.TRIANGLE_STRIP, vertices=n * 2)
        self._set_additive(False)
        self.stats["draws"] += 1

    # ---------------------------------------------------------------- 资源
    def draw_planet(self, mesh: Mesh3D, model: np.ndarray, view_proj: np.ndarray,
                    albedo: moderngl.Texture,
                    band_a: tuple[float, float, float] = (0.34, 0.42, 0.58),
                    band_b: tuple[float, float, float] = (0.10, 0.16, 0.26),
                    rim_color: tuple[float, float, float] = (0.34, 0.58, 0.86),
                    sky_color: tuple[float, float, float] = (0.16, 0.22, 0.34),
                    planet_light: tuple[float, float, float] = (-0.72, 0.26, 0.64),
                    gain: float = 1.0,
                    alpha: float = 1.0) -> None:
        """画一颗带烘焙贴图的巨行星。model 里的 rotate_y 就是自转。

        ``albedo`` 是 ``planetbake.bake_albedo()`` 的结果上传成的 2D 纹理，
        已经在 ``Planet3D`` 里建好 mipmap，这里只负责绑到 0 号纹理单元。
        """
        p = self.prog_planet
        p.set("u_mvp", math3d.mat_mul(view_proj, model))
        p.set("u_model", model)
        p.set("u_normal_mat", math3d.normal_matrix(model))
        albedo.use(location=0)
        p.set("u_albedo", 0)
        p.set("u_light_dir", tuple(float(c) for c in self._light_dir))
        p.set("u_planet_light", tuple(float(c) for c in planet_light))
        p.set("u_light_color", tuple(float(c) for c in self._light_color))
        p.set("u_cam_pos", tuple(float(c) for c in self._cam_pos))
        p.set("u_ambient", float(self._ambient))
        p.set("u_fog_density", float(self._fog_density))
        p.set("u_fog_color", tuple(float(c) for c in self._fog_color))
        p.set("u_band_a", tuple(float(c) for c in band_a))
        p.set("u_band_b", tuple(float(c) for c in band_b))
        p.set("u_gain", float(gain))
        p.set("u_rim_color", tuple(float(c) for c in rim_color))
        p.set("u_sky_color", tuple(float(c) for c in sky_color))
        p.set("u_rim_power", 3.4)
        p.set("u_alpha", float(alpha))
        mesh.render()
        self.stats["draws"] += 1

    def draw_ring(self, mesh: Mesh3D, model: np.ndarray, view_proj: np.ndarray,
                  planet_center: tuple[float, float, float],
                  planet_radius: float,
                  inner: float,
                  outer: float,
                  color_a: tuple[float, float, float] = (0.62, 0.54, 0.44),
                  color_b: tuple[float, float, float] = (0.22, 0.19, 0.18),
                  planet_light: tuple[float, float, float] = (-0.72, 0.26, 0.64),
                  gain: float = 1.0,
                  alpha: float = 1.0) -> None:
        """画环带。半透明，用非加法混合，且必须在行星之后画。"""
        p = self.prog_ring
        p.set("u_mvp", math3d.mat_mul(view_proj, model))
        p.set("u_model", model)
        p.set("u_color_a", tuple(float(c) for c in color_a))
        p.set("u_color_b", tuple(float(c) for c in color_b))
        p.set("u_cam_pos", tuple(float(c) for c in self._cam_pos))
        p.set("u_light_dir", tuple(float(c) for c in planet_light))
        p.set("u_planet_center", tuple(float(c) for c in planet_center))
        p.set("u_planet_radius", float(planet_radius))
        p.set("u_inner", float(inner))
        p.set("u_outer", float(outer))
        p.set("u_alpha", float(alpha))
        p.set("u_gain", float(gain))
        p.set("u_fog_density", float(self._fog_density))
        p.set("u_fog_color", tuple(float(c) for c in self._fog_color))
        # 环带是预乘 alpha，必须显式设回普通混合
        self._set_additive(False)
        mesh.render()
        self.stats["draws"] += 1

    def make_mesh(self, data: MeshData, lit: bool = True) -> Mesh3D:
        prog = self.prog_lit.prog if lit else self.prog_flat.prog
        return Mesh3D(self.ctx, data, prog)

    def make_planet_mesh(self, data: MeshData) -> Mesh3D:
        """行星用自己的着色器，VAO 的属性绑定必须绑到那个 program 上。"""
        return Mesh3D(self.ctx, data, self.prog_planet.prog)

    def make_ring_mesh(self, data: MeshData) -> Mesh3D:
        """环带同理：VAO 要绑 ring 着色器。"""
        return Mesh3D(self.ctx, data, self.prog_ring.prog)

    def release(self) -> None:
        try:
            self.ctx.release()
        except Exception:
            pass
