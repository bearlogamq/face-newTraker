"""Project shaded OpenGL geometry onto a fixed grid of monochrome glyphs."""

import math
import random
from dataclasses import dataclass, replace

import cv2
import numpy as np

from frame_size import HEIGHT, WIDTH


@dataclass(frozen=True)
class EffectPattern:
    variant: int = 0
    heading: float = 0.0
    strength: float = 1.0

    def next(self):
        return EffectPattern((self.variant+random.randrange(1,3))%3,
                             random.uniform(0,math.tau),random.uniform(.91,1.14))


DEFAULT_PATTERN = EffectPattern()


@dataclass
class TimedEffect:
    duration: float
    interval: tuple[int, int]
    intensity: int = 100
    enabled: bool = True
    automatic: bool = True
    next_at: float = 0.0
    until: float = 0.0
    pattern: EffectPattern = DEFAULT_PATTERN

    def schedule(self, elapsed):
        self.next_at = elapsed + random.uniform(*self.interval)

    def start(self, now, elapsed):
        self.pattern = self.pattern.next()
        self.until = now+self.duration
        self.schedule(elapsed)

    def level(self, now):
        return max(0.0,min(1.0,(self.until-now)/self.duration))


@dataclass
class RainSettings:
    enabled: bool = True
    density: int = 100
    speed: int = 100
    brightness: int = 100


class AsciiEffects:
    def __init__(self, elapsed=0.0):
        self.effects = {"Pulse": TimedEffect(1.55,(3,6)),
                        "Echo": TimedEffect(2.15,(8,12)),
                        "Glitch": TimedEffect(.29,(7,12))}
        self.rain = RainSettings()
        self.rain_clock = elapsed
        self.resume(elapsed)

    def resume(self, elapsed):
        self.rain_at = elapsed
        for effect in self.effects.values():
            effect.until = 0.0
            effect.schedule(elapsed)

    @property
    def patterns(self):
        return tuple(replace(effect.pattern,strength=effect.pattern.strength*effect.intensity/100)
                     for effect in self.effects.values())

    def trigger(self, name, now, elapsed):
        effect = self.effects[name]
        if effect.enabled:
            effect.start(now,elapsed)

    def page(self, name):
        return self.rain if name == "Rain" else self.effects[name]

    def slider_range(self, page, field):
        if field == "interval":
            effect = self.effects[page]
            low,high = effect.interval
            return math.ceil(effect.duration),30-(high-low)
        return 10,180

    def set_value(self, page, field, value, elapsed):
        settings = self.page(page)
        if field == "enabled":
            if settings.enabled != value:
                settings.enabled = value
                if page != "Rain":
                    settings.until = 0.0
                    settings.schedule(elapsed)
            return
        if field == "automatic":
            if settings.automatic != value:
                settings.automatic = value
                settings.schedule(elapsed)
            return
        minimum,maximum = self.slider_range(page,field)
        value = max(minimum,min(maximum,value))
        if field == "interval":
            low,high = settings.interval
            if value != low:
                settings.interval = value,value+high-low
                settings.schedule(elapsed)
        else:
            setattr(settings,field,value)

    def levels(self, now, elapsed, automatic):
        self.rain_clock += max(0,elapsed-self.rain_at)*self.rain.speed/100
        self.rain_at = elapsed
        if automatic:
            for effect in self.effects.values():
                if effect.enabled and effect.automatic and elapsed >= effect.next_at:
                    effect.start(now,elapsed)
        return tuple(effect.level(now) for effect in self.effects.values())


class AsciiCharacter:
    def __init__(self, background):
        self.cell_width = 6
        self.cell_height = 8
        self.columns = (WIDTH + self.cell_width - 1) // self.cell_width
        self.rows = (HEIGHT + self.cell_height - 1) // self.cell_height
        self.background = np.rint(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY) * .19).astype(np.uint8)
        y, x = np.indices((self.rows, self.columns), dtype=np.float32)
        self.ripple_pattern = x * .49 + y * .77
        self.depth = .70 + .30 * y / self.rows
        self.theta = np.arctan2((y-self.rows*.47)*1.32, x-self.columns*.5)
        self.flow_x, self.flow_y = x,y
        self.video_grid = None
        glyphs = []
        for symbol in " .,:;-+=*ioxO%#@":
            tile = np.zeros((self.cell_height, self.cell_width), np.uint8)
            (width, _), _ = cv2.getTextSize(symbol, cv2.FONT_HERSHEY_PLAIN, .52, 1)
            cv2.putText(tile, symbol, ((self.cell_width - width) // 2, 7),
                        cv2.FONT_HERSHEY_PLAIN, .52, 255, 1, cv2.LINE_AA)
            glyphs.append(tile)
        ordered = np.stack(sorted(glyphs, key=np.sum))
        brightness = .42 + .58 * np.linspace(0, 1, len(ordered)) ** .85
        self.atlas = np.rint(ordered * brightness[:, None, None]).astype(np.uint8)
        self.levels = len(self.atlas)
        dim = self.atlas // 3
        self.combined_atlas = np.concatenate((self.atlas,dim))
        self.peak = self.atlas.max(axis=(1,2))
        rng = np.random.default_rng(815)
        self.rain_seeds = rng.random(self.columns)
        self.rain_phase = rng.uniform(0,self.rows+22,self.columns).astype(np.float32)
        self.rain_speed = rng.uniform(13,36,self.columns).astype(np.float32)
        self.rain_length = rng.uniform(7,20,self.columns).astype(np.float32)
        self.rain_codes = rng.integers(6,self.levels,(self.rows,self.columns))
        self.drift_layers = []
        for density, intensity in ((.54, .24), (.19, .37)):
            indices = rng.integers(2, 9, (self.rows, self.columns))
            indices[rng.random(indices.shape) > density] = 0
            layer = self._expand(self.atlas[indices])
            self.drift_layers.append(np.rint(layer * intensity).astype(np.uint8))

    def _expand(self, tiles):
        return tiles.transpose(0, 2, 1, 3).reshape(
            self.rows * self.cell_height, self.columns * self.cell_width)[:HEIGHT, :WIDTH]

    def _floating_background(self, time_seconds):
        back_x = -7 * time_seconds + 13 * math.sin(.48 * time_seconds)
        back_y = -9 * time_seconds
        front_x = 12 * time_seconds + 22 * math.sin(.39 * time_seconds)
        front_y = -18 * time_seconds + 13 * math.sin(.51 * time_seconds)
        far = cv2.warpAffine(self.drift_layers[0], np.float32(((1, 0, back_x), (0, 1, back_y))),
                             (WIDTH, HEIGHT), borderMode=cv2.BORDER_WRAP)
        near = cv2.warpAffine(self.drift_layers[1], np.float32(((1, 0, front_x), (0, 1, front_y))),
                              (WIDTH, HEIGHT), borderMode=cv2.BORDER_WRAP)
        return cv2.max(self.background,cv2.add(far,near))

    def _line_glyphs(self,time_seconds):
        # Two slow undulations modulate a field of broken, drifting wave lines.
        t = time_seconds
        x, y = self.flow_x, self.flow_y
        curve = y + 3.8*np.sin(.052*x+.70*t) + 2.4*np.sin(.088*x-.38*t)
        ridge = np.exp(-((np.remainder(curve-1.6*t,15.0)-7.5)/1.30)**2)
        shimmer = .30+.70*np.maximum(0,np.sin(.19*x+.12*y-.72*t))**2
        return np.rint(8*ridge*shimmer).astype(np.intp)

    @staticmethod
    def _front(distance, progress):
        travel = min(1.0,progress/.88)
        return 2.1 + (float(distance.max())+10)*travel*(1.24-.24*travel)

    @staticmethod
    def _envelope(progress, attack=.13):
        start = math.sin(min(1.0,progress/attack)*math.pi/2)
        end = max(0.0,min(1.0,(1-progress)/.28))
        return start*end*end*(3-2*end)

    def _ripple(self, distance, remaining, pattern=DEFAULT_PATTERN):
        progress = 1 - remaining
        azimuth = self.theta-pattern.heading
        if pattern.variant == 1:
            # A broad double ring with opposing lobes along the crest.
            field = distance*(.88+.20*np.cos(2*azimuth))
            offset = field-self._front(field,progress)
            outer = np.exp(-((offset-5.0)/2.8)**2)
            inner = np.exp(-((offset+6.0)/3.2)**2)
            pattern_weight = .58+.42*np.cos(2*azimuth-progress*5)**2
            return np.minimum(1,(1.17*outer+.90*inner)*pattern_weight
                              *self._envelope(progress)*pattern.strength)
        if pattern.variant == 2:
            # A stretched surge, strongest on a different side each time.
            direction = np.cos(azimuth)
            field = distance*(1.0+.33*direction)
            offset = field-self._front(field,progress)
            swell = np.exp(-(offset/7.6)**2)
            edge = np.exp(-((offset-5.4)/2.25)**2)
            bias = .54+.46*(direction+1)*.5
            return np.minimum(1,(1.28*swell+.59*edge)*bias
                              *self._envelope(progress)*pattern.strength)
        offset = distance - self._front(distance,progress)
        crest = np.exp(-(offset/4.7)**2)
        rim = np.exp(-((offset-3.1)/2.0)**2)
        tail = np.exp(-((offset+8.5)/4.3)**2)
        halo = np.exp(-((offset+1.6)/10.5)**2)
        sparks = .92 + .08 * np.sin(self.ripple_pattern + pattern.heading - 14 * progress)
        energy = (1.19*crest+.75*rim+.72*tail+.44*halo)*pattern.strength
        return np.minimum(1,energy)*self.depth*sparks*self._envelope(progress)

    def _echo(self, distance, remaining, pattern=DEFAULT_PATTERN):
        progress = 1 - remaining
        if pattern.variant:
            along = ((self.flow_x-self.columns*.5)*math.cos(pattern.heading)
                     +(self.flow_y-self.rows*.5)*1.32*math.sin(pattern.heading))
            across = (-(self.flow_x-self.columns*.5)*math.sin(pattern.heading)
                      +(self.flow_y-self.rows*.5)*1.32*math.cos(pattern.heading))
            field = along + 7*np.sin(.10*across+4*progress)
            span = float(np.abs(field).max())+12
            live = min(1.0,progress/.90)
            if pattern.variant == 1:
                # Diagonal ribbons cross the entire frame on a single pass.
                offset = field-span*(2*live-1)
                stripes = np.exp(-(offset/5.6)**2)+.70*np.exp(-((offset+9)/3.6)**2)
            else:
                # Split the frame through the middle and sweep toward both edges.
                offset = np.abs(field)-span*live
                stripes = np.exp(-(offset/6.4)**2)+.68*np.exp(-((offset+7)/3.4)**2)
            return np.minimum(1,1.32*stripes*pattern.strength)*self._envelope(progress,.12)
        angle = -2.35 + pattern.heading + progress * 6.6
        around = self.theta - angle
        arcs = .31 + 1.16*np.maximum(0,np.cos(around))**4
        arcs += 1.04*np.maximum(0,np.cos(around-math.pi+.23))**6
        radius = self._front(distance,progress)+2.5
        contour = np.exp(-((distance-radius)/5.5)**2)
        trailing = np.exp(-((distance-radius+7.5)/3.2)**2)
        return np.minimum(1,arcs*(contour+.67*trailing)*pattern.strength)*self._envelope(progress,.15)

    def _rain(self, time_seconds, density=100, brightness=100):
        wind = math.sin(.49*time_seconds)*.65 + math.sin(.93*time_seconds+.4)*.35
        heads = self.rain_phase + self.rain_speed*time_seconds + 3.2*np.sin(
            self.rain_phase*.11 + .66*time_seconds)
        tail = np.remainder(heads-self.flow_y,self.rows+22)
        strength = np.clip(1-tail/self.rain_length,0,1)**1.55
        strength *= self.rain_seeds < .24*density/100
        tiles = self.atlas[self.rain_codes] * (.0082*brightness*strength[:,:,None,None])
        red = self._expand(np.minimum(255,tiles).astype(np.uint8))
        shear = wind*.048
        red = cv2.warpAffine(red,np.float32(((1,shear,-shear*HEIGHT/2),(0,1,0))),
                             (WIDTH,HEIGHT),borderMode=cv2.BORDER_WRAP)
        return cv2.merge((red//9,red//7,red))

    def _glitch_character(self, ink, mask, amount, time_seconds, pattern=DEFAULT_PATTERN):
        amount = min(1.0,amount*pattern.strength)
        visible = np.flatnonzero(mask.any(axis=1))
        if visible.size < 8:
            return
        shift = round(24*amount)
        if shift == 0:
            return
        seed = round(pattern.heading*1_000_000) ^ (int(time_seconds*19)*32749)
        rng = random.Random(seed)
        for row in rng.sample(visible.tolist(),1+pattern.variant):
            height = rng.randint(2,4)
            offset = rng.choice((-1,1))*rng.randint(max(1,shift//2),shift)
            region = np.s_[row:row+height]
            ink[region] = np.roll(ink[region],offset,axis=1)
            mask[region] = np.roll(mask[region],offset,axis=1)

    def _deform_video(self, video, distance, pulse, echo, ripple, echo_remaining, echo_pattern):
        """Move and brighten the video under the same wave fronts as the glyph effects."""
        dx = cv2.Sobel(distance,cv2.CV_32F,1,0,ksize=3)
        dy = cv2.Sobel(distance,cv2.CV_32F,0,1,ksize=3)
        magnitude = np.maximum(1,np.hypot(dx,dy))
        normal_x, normal_y = dx/magnitude,dy/magnitude
        radial = 53 * pulse * np.cos(.44*distance-25*(1-ripple))
        tangent = 46 * echo * np.cos(.30*distance-15*(1-echo_remaining))
        sideways_x,sideways_y = -normal_y,normal_x
        if echo_pattern.variant:
            sideways_x = -math.sin(echo_pattern.heading)
            sideways_y = math.cos(echo_pattern.heading)
            if echo_pattern.variant == 2:
                facing = np.sign((self.flow_x-self.columns*.5)*sideways_y
                                 -(self.flow_y-self.rows*.5)*sideways_x)
                tangent *= facing
        flow = np.stack((normal_x*radial+sideways_x*tangent,
                         normal_y*radial+sideways_y*tangent),axis=-1).astype(np.float32)
        if self.video_grid is None:
            y,x = np.indices((HEIGHT,WIDTH),dtype=np.float32)
            self.video_grid = np.stack((x,y),axis=-1)
        mapping = self.video_grid-cv2.resize(flow,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)
        moved = cv2.remap(video,mapping,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        energy = np.maximum(pulse,echo)
        light = cv2.resize(energy.astype(np.float32),(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)
        bright = cv2.convertScaleAbs(moved,alpha=2.28)
        return cv2.blendLinear(moved,bright,1-light,light)

    def render(self, rgba, ripple=0.0, echo=0.0, time_seconds=0.0, video=None,
               rain=False, glitch=0.0, patterns=None, rain_params=None):
        pulse_pattern,echo_pattern,glitch_pattern = patterns or (DEFAULT_PATTERN,)*3
        size = (self.columns,self.rows)
        channels = cv2.resize(rgba,size,interpolation=cv2.INTER_AREA)
        light = channels[:,:,0].astype(np.float32) / 255
        coverage = channels[:,:,-1]
        indices = np.rint(light ** .76 * (self.levels - 1)).astype(np.intp)
        cells = (coverage >= 36).astype(np.uint8)
        glyphs = self._line_glyphs(time_seconds)
        background_indices = glyphs+self.levels
        if ripple > 0 or echo > 0:
            distance = cv2.distanceTransform(1 - cells, cv2.DIST_L2, cv2.DIST_MASK_5)
            ripple, echo = min(1.0,ripple),min(1.0,echo)
            pulse_energy = self._ripple(distance,ripple,pulse_pattern) if ripple > 0 else 0
            echo_energy = self._echo(distance,echo,echo_pattern) if echo > 0 else 0
            energy = np.maximum(pulse_energy,echo_energy)
            if video is not None:
                video = self._deform_video(video,distance,pulse_energy,echo_energy,ripple,echo,echo_pattern)
                energy *= .63
            effects = np.rint(energy*(self.levels-1)).astype(np.intp)
            background_indices = np.where(self.peak[effects]>=self.peak[glyphs]//3,
                                          effects,background_indices)
        codes = np.where(cells,indices,background_indices)
        ink = self._expand(self.combined_atlas[codes])
        mask = cv2.resize(cells,(self.columns*self.cell_width,self.rows*self.cell_height),
                          interpolation=cv2.INTER_NEAREST)[:HEIGHT,:WIDTH]
        if glitch > 0:
            backdrop = self._expand(self.combined_atlas[background_indices])
            self._glitch_character(ink,mask,glitch,time_seconds,glitch_pattern)
        else:
            backdrop = ink
        frame = cv2.max(backdrop,self._floating_background(time_seconds))
        if video is not None or rain:
            colored = cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)
            if video is not None:
                cv2.max(video,colored,colored)
            if rain:
                cv2.max(colored,self._rain(*(rain_params or (time_seconds,100,100))),colored)
            cv2.copyTo(cv2.cvtColor(ink,cv2.COLOR_GRAY2BGR),mask,colored)
            return colored
        cv2.copyTo(ink,mask,frame)
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
