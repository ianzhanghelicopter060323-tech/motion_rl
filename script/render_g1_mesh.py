"""Render a G1 mesh recording using OpenGL through EGL, including Mesa software EGL."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERTEX = """
#version 330
uniform mat4 camera;
uniform mat4 links[64];
in vec3 local_position;
in vec3 local_normal;
in vec3 base_color;
in int body;
out vec3 world_normal;
out vec3 color;
void main() {
    mat4 transform = links[body];
    gl_Position = camera * transform * vec4(local_position, 1.0);
    world_normal = mat3(transform) * local_normal;
    color = base_color;
}
"""

FRAGMENT = """
#version 330
in vec3 world_normal;
in vec3 color;
out vec4 pixel;
void main() {
    vec3 n = normalize(world_normal);
    float key = max(dot(n, normalize(vec3(0.5, -0.65, 1.0))), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.5, 0.4, 0.6))), 0.0);
    float rim = max(dot(n, normalize(vec3(-0.7, 0.6, 0.8))), 0.0);
    vec3 lit = max(color, vec3(0.035)) * (0.33 + 0.56 * key + 0.17 * fill)
               + vec3(0.06, 0.08, 0.11) * rim;
    pixel = vec4(pow(clamp(lit, 0.0, 1.0), vec3(0.72)), 1.0);
}
"""

FLOOR_VERTEX = """
#version 330
uniform mat4 camera;
in vec2 point;
out vec2 ground;
void main() {
    ground = point;
    gl_Position = camera * vec4(point, 0.0, 1.0);
}
"""

FLOOR_FRAGMENT = """
#version 330
uniform vec2 robot_xy;
in vec2 ground;
out vec4 pixel;
void main() {
    vec2 grid = abs(fract(ground + 0.5) - 0.5) / max(fwidth(ground), vec2(0.001));
    float line = 1.0 - min(min(grid.x, grid.y), 1.0);
    vec2 offset = (ground - robot_xy - vec2(-0.07, 0.08)) / vec2(0.32, 0.29);
    float shadow = exp(-dot(offset, offset));
    float fade = exp(-0.13 * length(ground - robot_xy));
    vec3 color = mix(vec3(0.062, 0.086, 0.122), vec3(0.135, 0.176, 0.230), fade);
    color += vec3(0.085, 0.100, 0.118) * line * fade;
    pixel = vec4(color * (1.0 - 0.36 * shadow), 1.0);
}
"""


def transforms(pos, quat):
    w, x, y, z = quat.T
    matrix = np.tile(np.eye(4, dtype=np.float32), (64, 1, 1))
    matrix[:len(pos), :3, :3] = np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]).transpose(2, 0, 1)
    matrix[:len(pos), :3, 3] = pos
    return matrix


def camera_matrix(center, angle, aspect):
    eye = center + np.array([3.5 * np.cos(angle), 3.5 * np.sin(angle), 1.15])
    look = center - eye
    look /= np.linalg.norm(look)
    right = np.cross(look, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    view = np.eye(4)
    view[:3, :3] = np.stack([right, up, -look])
    view[:3, 3] = -view[:3, :3] @ eye
    scale = 1.02
    projection = np.diag([1 / (scale * aspect), 1 / scale, -2 / 48, 1])
    projection[2, 3] = -1
    return (projection @ view).astype(np.float32)


def vertex_normals(vertices, faces):
    normals = np.zeros_like(vertices)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in faces.T:
        np.add.at(normals, corner, normal)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def render(data, output, presentation=False):
    ctx = moderngl.create_standalone_context(backend="egl")
    print(f"OpenGL renderer: {ctx.info['GL_RENDERER']}", flush=True)
    width, height = (1920, 1080) if presentation else (960, 540)
    target = ctx.simple_framebuffer((width, height))
    robot = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
    floor = ctx.program(vertex_shader=FLOOR_VERTEX, fragment_shader=FLOOR_FRAGMENT)
    vertices, faces = data["vertices"], data["faces"]
    if data["pos"].shape[1] > 64:
        raise ValueError("Renderer supports at most 64 articulated links")
    vertex_data = np.column_stack([vertices, vertex_normals(vertices, faces), data["colors"]])
    body_ids = data["links"]
    robot_vao = ctx.vertex_array(robot, [
        (ctx.buffer(vertex_data.tobytes()), "3f 3f 3f", "local_position", "local_normal", "base_color"),
        (ctx.buffer(body_ids.tobytes()), "1i", "body"),
    ], ctx.buffer(faces.tobytes()))
    ground = np.array([[-90, -90], [90, -90], [90, 90], [-90, -90], [90, 90], [-90, 90]], dtype="f4")
    floor_vao = ctx.vertex_array(floor, [(ctx.buffer(ground.tobytes()), "2f", "point")])
    ctx.enable(moderngl.DEPTH_TEST)
    w, x, y, z = data["quat"][:, 0].T
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    if presentation:
        # Smooth the follow camera over 0.5 s without modifying the poses.
        radius = round(float(data["fps"]) / 4)
        window = 2 * radius + 1
        yaw = np.convolve(np.pad(np.unwrap(yaw), radius, mode="edge"), np.ones(window) / window, "valid")
    title = ImageFont.truetype("DejaVuSans.ttf", 27)
    details = ImageFont.truetype("DejaVuSans.ttf", 18)
    fps = float(data["fps"])
    command = float(data["command"])
    footnote = f"Isaac Lab simulation  /  Original G1 USD meshes  /  {data['checkpoint']}"
    with TemporaryDirectory(dir=output.parent) as work:
        video = Path(work) / output.name
        with imageio.get_writer(video, fps=fps, codec="libx264", macro_block_size=1,
                                pixelformat="yuv420p", output_params=["-movflags", "+faststart", "-threads", "4"],
                                **({"quality": None, "ffmpeg_params": ["-crf", "15"]} if presentation else {})) as writer:
            for i, (pos, quat, root, speed) in enumerate(zip(data["pos"], data["quat"], data["root"], data["speed"])):
                matrix = camera_matrix(np.array([root[0], root[1], 0.69]), yaw[i if presentation else 0] - 1.05, width / height)
                packed = matrix.T.tobytes()
                target.use()
                target.clear(0.055, 0.074, 0.11)
                floor["camera"].write(packed)
                floor["robot_xy"].value = tuple(root[:2])
                floor_vao.render()
                robot["camera"].write(packed)
                robot["links"].write(transforms(pos, quat).transpose(0, 2, 1).tobytes())
                robot_vao.render()
                image = Image.frombytes("RGB", (width, height), target.read(components=3)).transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM,
                )
                if presentation:
                    writer.append_data(np.asarray(image))
                    continue
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, width, 77), fill="#101a2a")
                draw.text((25, 10), f"UNITREE G1  |  {data['control']}", fill="#ecf4ff", font=title)
                draw.text((26, 46), f"Command {command:.1f} m/s    Measured vx {speed:+.2f} m/s"
                                    f"    Time {i/fps:04.1f} s", fill="#bac9df", font=details)
                draw.rectangle((0, height - 33, width, height), fill="#101a2a")
                draw.text((26, height - 27), footnote, fill="#bac9df", font=details)
                writer.append_data(np.asarray(image))
        video.rename(output)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--presentation", action="store_true", help="1080p following heading without overlays")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("--output must specify a new .mp4 file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as archive:
        render(dict(archive), args.output, args.presentation)


if __name__ == "__main__":
    main()
