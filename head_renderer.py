"""Render the rigged ASCII avatar through OpenGL."""

import json
import struct

import cv2
import numpy as np

from face_motion import MODEL_DIR, gaze_offsets, pose_rotation


REFERENCE_MODEL = MODEL_DIR / "reference-character.glb"
ASCII_SIZE = (560, 356)
COMPONENTS = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
LANES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


class HeadAsset:
    def __init__(self, path):
        blob = path.read_bytes()
        json_size, = struct.unpack_from("<I", blob, 12)
        document = json.loads(blob[20:20 + json_size])
        payload = memoryview(blob)[28 + json_size:]
        views = document["bufferViews"]

        def read(view_index, offset, dtype, count, lanes):
            view = views[view_index]
            stride = view.get("byteStride", np.dtype(dtype).itemsize * lanes)
            return np.ndarray((count, lanes), dtype=dtype, buffer=payload,
                              offset=view.get("byteOffset", 0) + offset,
                              strides=(stride, np.dtype(dtype).itemsize))

        def accessor(index):
            item = document["accessors"][index]
            args = COMPONENTS[item["componentType"]], item["count"], LANES[item["type"]]
            if "bufferView" in item:
                data = read(item["bufferView"], item.get("byteOffset", 0), *args)
            else:
                data = np.zeros((args[1], args[2]), dtype=args[0])
            if "sparse" in item:
                sparse = item["sparse"]
                indices, values = sparse["indices"], sparse["values"]
                rows = read(indices["bufferView"], indices.get("byteOffset", 0),
                            COMPONENTS[indices["componentType"]], sparse["count"], 1).ravel()
                data = data.copy()
                data[rows] = read(values["bufferView"], values.get("byteOffset", 0),
                                  args[0], sparse["count"], args[2])
            return data

        mesh = document["meshes"][0]
        primitive = mesh["primitives"][0]
        attrs = primitive["attributes"]
        self.positions = accessor(attrs["POSITION"])
        self.normals = accessor(attrs["NORMAL"])
        self.uv = accessor(attrs["TEXCOORD_0"])
        self.indices = accessor(primitive["indices"]).astype(np.uint32)
        self.names = mesh["extras"]["targetNames"]
        self.deltas = np.stack([accessor(target["POSITION"]) for target in primitive["targets"]])
        surface = document["materials"][primitive["material"]]["pbrMetallicRoughness"]
        source = document["textures"][surface["baseColorTexture"]["index"]]["source"]
        view = views[document["images"][source]["bufferView"]]
        start = view.get("byteOffset", 0)
        image = cv2.imdecode(np.frombuffer(payload[start:start + view["byteLength"]], np.uint8),
                             cv2.IMREAD_COLOR)
        self.texture = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class HeadRenderer:
    @classmethod
    def load(cls):
        if not REFERENCE_MODEL.is_file():
            raise FileNotFoundError(f"3D model missing: {REFERENCE_MODEL}")
        return cls(HeadAsset(REFERENCE_MODEL))

    def __init__(self, asset):
        import moderngl

        self.asset = asset
        self.size = ASCII_SIZE
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.program = self.ctx.program(vertex_shader="""
            #version 330
            uniform mat3 rotation;
            uniform mat3 shoulder_rotation;
            uniform vec2 center;
            uniform vec2 scale;
            uniform float breath;
            in vec3 position;
            in vec3 normal;
            in vec2 uv;
            out vec3 surface_normal;
            out vec2 texcoord;
            out vec3 local_position;
            out float garment;
            out float hair_surface;
            out vec3 local_normal;
            void main() {
                bool torso = uv.x > .998 && uv.y < .002;
                bool neck = uv.x > .91 && uv.x < .98
                                        && uv.y > .61 && uv.y < .70;
                bool hair = uv.x > .987 && uv.x < .994
                                            && uv.y > .79 && uv.y < .81;
                float follow = (torso || neck) ? 0.0 : 1.0;
                if (hair) follow = mix(.38, 1.0, smoothstep(-.19, -.03, position.y));
                vec3 pivot = vec3(0, -.145, -.080);
                vec3 breathing = position;
                if (torso) {
                    breathing.x *= 1.0+.013*breath;
                    breathing.y += .0029*breath;
                    breathing.z += .0040*breath;
                }
                vec3 shoulder = shoulder_rotation * (breathing - pivot) + pivot;
                // The torso and neck share one rigid transform. The head
                // articulates at the top of that neck without pulling its mesh.
                vec3 joint = vec3(0, -.094, -.075);
                vec3 socket = shoulder_rotation * (joint-pivot) + pivot;
                vec3 head = rotation * (position-joint-vec3(0,.010,0)) + socket;
                vec3 q = mix(shoulder, head, follow);
                float perspective = .80 / (.80 - q.z);
                gl_Position = vec4(center + q.xy * scale * perspective, -3.0 * q.z, 1);
                surface_normal = mix(shoulder_rotation * normal, rotation * normal, follow);
                texcoord = uv;
                local_position = position;
                garment = torso ? 1.0 : 0.0;
                hair_surface = hair ? 1.0 : 0.0;
                local_normal = normal;
            }
        """, fragment_shader="""
            #version 330
            uniform sampler2D portrait_texture;
            uniform vec2 right_gaze;
            uniform vec2 left_gaze;
            uniform vec2 eye_openness;
            in vec3 surface_normal;
            in vec2 texcoord;
            in vec3 local_position;
            in float garment;
            in float hair_surface;
            in vec3 local_normal;
            out vec4 pixel;
            float reference_crop(vec2 uv) {
                return texture(portrait_texture,
                    (vec2(505.5,.5)+clamp(uv,0.0,1.0)*639.0)/vec2(textureSize(portrait_texture,0))).r;
            }
            vec2 pendant_mark(vec2 mapped) {
                vec2 uv = (mapped-vec2(.453,.865))/vec2(.094,.109);
                if (any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) return vec2(0);
                float paper = texture(portrait_texture,(vec2(2.5,645.5)+119.0*uv)
                                      /vec2(textureSize(portrait_texture,0))).r;
                float ink = 1.0-smoothstep(.18,.94,paper);
                float plate = 1.0-smoothstep(.43,.50,length(uv-vec2(.5)));
                return vec2(ink,max(plate,ink));
            }
            float reference_eye(float base, vec2 d, vec2 gaze, float open) {
                float eye = max(0.0, 1.0-(d.x*d.x)/(23.0*23.0));
                float socket = (1.0-smoothstep(.35,1.0,length(d/vec2(25.0,13.0))));
                float lash = (1.0-smoothstep(1.0,4.1,abs(d.y+13.0-.010*d.x*d.x)))
                             * (1.0-smoothstep(15.0,25.0,abs(d.x)));
                base *= 1.0-.64*max(socket,lash);
                float visible = smoothstep(0.0,2.1,9.3 * eye * open - abs(d.y));
                vec2 pupil = d - gaze * vec2(1.25,1.20);
                float iris = 1.0-smoothstep(5.4,8.0,length(pupil));
                float glint = 1.0-smoothstep(.8,2.8,length(pupil-vec2(-2.6,-2.8)));
                return mix(base,mix(.99,.035,iris)+.72*glint,visible);
            }
            float reference_shade(vec2 location, float key, float rim) {
                vec2 mapped = vec2(.5 + 2.55*local_position.x, .417 - 1.97*local_position.y);
                if (garment > .5) {
                    float cloth = reference_crop(mapped);
                    float x = abs(mapped.x-.5);
                    float chain = (1.0-smoothstep(.004,.012,abs(mapped.y-.874+.62*x)))
                                  * (1.0-smoothstep(.13,.20,x));
                    vec2 mark = pendant_mark(mapped);
                    float front = smoothstep(-.043,-.02,local_position.z);
                    float shirt = (.13+.75*cloth*(.68+.32*key))*(1.0-.82*chain*front);
                    return mix(shirt,.98-.93*mark.x,mark.y*front);
                }
                if (hair_surface > .5) {
                    float curve = abs(local_position.x) - .65*pow(.18-local_position.y,2.0);
                    float strands = .064*sin(370.0*curve+27.0*local_position.y)
                                  + .026*sin(690.0*curve);
                    float pattern = reference_crop(mapped);
                    float rear = 1.0-smoothstep(-.16,-.075,local_position.z);
                    float side = max(smoothstep(.36,.88,abs(normalize(local_normal).x)),
                                     smoothstep(.056,.097,abs(local_position.x)));
                    float fill = max(side,rear);
                    pattern = mix(pattern,max(pattern,.69+.42*strands),.91*fill);
                    float hair_key = mix(key,.65,.82*fill);
                    float part = (1.0-smoothstep(.002,.012,abs(local_position.x)))
                                 * smoothstep(.10,.158,local_position.y) * (1.0-rear);
                    return (.21 + pattern*(.51+.21*hair_key) + strands + .12*rim
                            + .055*fill)*(1.0-.52*part);
                }
                if (location.x > 1035.0 && location.y > 230.0 && location.y < 321.0) {
                    return location.y < 266.0 ? .045 : .90;
                }
                float density = reference_crop(mapped);
                if (location.x < 505.0) {
                    density = texture(portrait_texture,
                        (clamp(location,vec2(0),vec2(504,614))+vec2(.5))
                        /vec2(textureSize(portrait_texture,0))).r;
                }
                float face = .13 + density * (.74+.16*key) + .12*rim;
                if (location.x < 505.0) {
                    face = reference_eye(face,location-vec2(206.0,292.3),right_gaze,eye_openness.x);
                    face = reference_eye(face,location-vec2(303.0,294.2),left_gaze,eye_openness.y);
                    vec2 mouth = location-vec2(253,421);
                    float width = 1.0-smoothstep(21.0,35.0,abs(mouth.x));
                    float lip = 1.0-smoothstep(1.0,4.5,abs(mouth.y+.0018*mouth.x*mouth.x));
                    float outline = 1.0-smoothstep(1.5,5.0,abs(mouth.y-9.0+.003*mouth.x*mouth.x));
                    face = face*(1.0-.78*lip*width)+.34*outline*width;
                }
                return face;
            }
            void main() {
                vec3 norm = normalize(surface_normal);
                float key = max(0.0, dot(norm, normalize(vec3(-.50,.50,1))));
                float rim = pow(1.0 - abs(norm.z), 2.3);
                pixel = vec4(reference_shade(texcoord*vec2(1138.0,615.0),key,rim),1.0,0.0,1.0);
            }
        """)
        self.vertex_buffer = self.ctx.buffer(asset.positions.tobytes(), dynamic=True)
        self.static_buffer = self.ctx.buffer(np.column_stack((asset.normals, asset.uv)).tobytes())
        self.index_buffer = self.ctx.buffer(asset.indices.tobytes())
        self.vao = self.ctx.vertex_array(self.program, [
            (self.vertex_buffer, "3f", "position"),
            (self.static_buffer, "3f 2f", "normal", "uv"),
        ], self.index_buffer)
        h, w = asset.texture.shape[:2]
        self.texture = self.ctx.texture((w, h), 3, asset.texture.tobytes(), alignment=1)
        self.texture.repeat_x = self.texture.repeat_y = False
        self.texture.build_mipmaps()
        width, height = self.size
        pixels_per_unit = 650
        self.program["scale"].value = (2 * pixels_per_unit / width, 2 * pixels_per_unit / height)
        self.channels = 2
        self.resolved = self.ctx.simple_framebuffer(self.size, components=self.channels)
        self.multisampled = self.ctx.simple_framebuffer(self.size, components=self.channels, samples=4)

    def render(self, gaze_x, gaze_y, pose, expressions, pinch, shoulders=None, time_seconds=0.0):
        weights = np.array([expressions.get(name, 0.0) for name in self.asset.names], np.float32)
        for i, name in enumerate(self.asset.names):
            if name.startswith("mouthSmile"):
                weights[i] = max(weights[i], pinch)
            elif name == "jawOpen":
                grin = (expressions.get("mouthSmileLeft", 0) + expressions.get("mouthSmileRight", 0)) / 2
                weights[i] = max(weights[i], .36 * pinch, .20 * grin)
        coordinates = self.asset.positions + np.einsum("i,ijk->jk", weights, self.asset.deltas)
        self.vertex_buffer.write(coordinates.tobytes())
        width, height = self.size
        if shoulders is None:
            shoulders = (0, 0, 0, 0, 0)
        pitch, yaw, roll, sx, sy = shoulders
        p, y, r = pose
        pose = (float(np.clip(p+.17*gaze_y,-.62,.62)),
                float(np.clip(y+.37*gaze_x,-1.05,1.05)),r)
        center_x = 48*sx
        center_y = 160 + 7*sy
        rotation = pose_rotation(pose).astype(np.float32)
        self.program["rotation"].write(rotation.T.tobytes())
        self.program["center"].value = (center_x / width, 1 - 2*center_y / height)
        shoulder_rotation = pose_rotation((.15 * pitch, .21 * yaw, .26 * roll)).astype(np.float32)
        self.program["shoulder_rotation"].write(shoulder_rotation.T.tobytes())
        self.program["breath"].value = float(.78*np.sin(time_seconds*1.52)+.22*np.sin(time_seconds*.63))
        right_gaze, left_gaze = gaze_offsets(expressions)
        self.program["right_gaze"].value = right_gaze
        self.program["left_gaze"].value = left_gaze
        self.program["eye_openness"].value = (
            1 - min(1.0, expressions.get("eyeBlinkRight", 0)),
            1 - min(1.0, expressions.get("eyeBlinkLeft", 0)),
        )
        self.texture.use(0)
        self.multisampled.use()
        self.multisampled.clear(0, 0, 0, 0)
        self.vao.render()
        self.ctx.copy_framebuffer(self.resolved, self.multisampled)
        return np.frombuffer(self.resolved.read(components=self.channels, alignment=1),
                             np.uint8).reshape(height,width,self.channels)[::-1]

    def close(self):
        self.ctx.release()
