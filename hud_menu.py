"""Mouse-operated panels for the OpenCV window."""

import cv2

from frame_size import WIDTH


BUTTON = (WIDTH-111, 12, WIDTH-12, 45)
ROWS = {"Hotkeys": (WIDTH-151, 51, WIDTH-12, 87),
        "Mode": (WIDTH-151, 87, WIDTH-12, 123),
        "Effects": (WIDTH-151, 123, WIDTH-12, 159)}
PANELS = {"Hotkeys": (WIDTH-385, 51, WIDTH-151, 229),
          "Mode": (WIDTH-385, 87, WIDTH-151, 191),
          "Effects": (WIDTH-401,123,WIDTH-151,344)}
MODES = {"Face": (WIDTH-372, 112, WIDTH-164, 143),
         "Hand": (WIDTH-372, 149, WIDTH-164, 180)}
EFFECT_X,EFFECT_Y,_,_ = PANELS["Effects"]
EFFECT_TABS = ("Pulse","Echo","Glitch","Rain")
EFFECT_TAB_BOXES = {
    name:(EFFECT_X+10+i*58,EFFECT_Y+12,EFFECT_X+65+i*58,EFFECT_Y+43)
    for i,name in enumerate(EFFECT_TABS)
}
EFFECT_ENABLED = (EFFECT_X+10,EFFECT_Y+53,EFFECT_X+239,EFFECT_Y+82)
EFFECT_AUTO = (EFFECT_X+10,EFFECT_Y+91,EFFECT_X+119,EFFECT_Y+120)
EFFECT_MANUAL = (EFFECT_X+126,EFFECT_Y+91,EFFECT_X+239,EFFECT_Y+120)
TRACK_LEFT,TRACK_RIGHT = EFFECT_X+17,EFFECT_X+231
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _contains(box, x, y):
    a, b, c, d = box
    return a <= x <= c and b <= y <= d


def _panel(frame, box, fill=(19, 20, 23), border=(76, 80, 90)):
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0,y0), (x1,y1), fill, -1)
    cv2.rectangle(frame, (x0,y0), (x1,y1), border, 1)


def _label(frame, text, x, y, scale=.48, color=(233, 233, 236)):
    cv2.putText(frame, text, (x,y), FONT, scale, color, 1, cv2.LINE_AA)


class HudMenu:
    def __init__(self):
        self.open = False
        self.active = None
        self.hovered = None
        self.hotkeys_bottom = PANELS["Hotkeys"][3]
        self.effect_tab = "Pulse"
        self.dragged_slider = None

    def effect_rows(self):
        labels,start = (("density","speed","brightness"),95) if self.effect_tab == "Rain" else (
            ("intensity","interval"),132)
        return [(field,EFFECT_Y+start+i*38) for i,field in enumerate(labels)]

    def effect_buttons(self):
        buttons = {("tab",name):box for name,box in EFFECT_TAB_BOXES.items()}
        buttons[("enabled",None)] = EFFECT_ENABLED
        if self.effect_tab != "Rain":
            buttons[("automatic",True)] = EFFECT_AUTO
            buttons[("automatic",False)] = EFFECT_MANUAL
        for field,y in self.effect_rows():
            buttons[("slider",field)] = (TRACK_LEFT-6,y+12,TRACK_RIGHT+6,y+34)
        return buttons

    def _slider_value(self, settings, field, x):
        low,high = settings.slider_range(self.effect_tab,field)
        ratio = max(0.0,min(1.0,(x-TRACK_LEFT)/(TRACK_RIGHT-TRACK_LEFT)))
        return self.effect_tab,field,round(low+(high-low)*ratio)

    def pointer(self, event, x, y, allow_mode, settings=None, flags=0):
        clicked = event == cv2.EVENT_LBUTTONDOWN
        previous_hover = self.hovered
        self.hovered = None
        if self.dragged_slider is not None:
            field = self.dragged_slider
            if settings is not None and (event == cv2.EVENT_LBUTTONUP or flags & cv2.EVENT_FLAG_LBUTTON):
                if event == cv2.EVENT_LBUTTONUP:
                    self.dragged_slider = None
                self.hovered = ("slider",field)
                return True,True,self._slider_value(settings,field,x)
            self.dragged_slider = None
        if _contains(BUTTON,x,y):
            self.hovered = "Menu"
            if clicked:
                self.open = not self.open
                self.active = None
            return True, clicked or self.hovered != previous_hover, None
        if not self.open:
            return False, self.hovered != previous_hover, None
        previous = self.active
        allowed = ("Hotkeys",)
        if allow_mode:
            allowed += ("Mode",)
        if settings is not None:
            allowed += ("Effects",)
        bounds = PANELS.get(previous)
        if previous == "Hotkeys":
            bounds = (*bounds[:3],self.hotkeys_bottom)
        if previous in allowed and _contains(bounds,x,y):
            actions = self.effect_buttons() if previous == "Effects" else MODES if previous == "Mode" else {}
            self.hovered = next((label for label,box in actions.items()
                                 if _contains(box,x,y)),None)
            if previous == "Effects" and clicked and self.hovered is not None:
                field,value = self.hovered
                if field == "tab":
                    self.effect_tab = value
                    return True,True,None
                if field == "slider":
                    self.dragged_slider = value
                    return True,True,self._slider_value(settings,value,x)
                if field == "enabled":
                    value = not settings.page(self.effect_tab).enabled
                return True,True,(self.effect_tab,field,value)
            return True, self.hovered != previous_hover, self.hovered if clicked else None
        self.active = next((name for name in allowed if _contains(ROWS[name],x,y)),None)
        self.hovered = self.active
        if self.active is None and clicked:
            self.open = False
            return True, True, None
        return self.active is not None, (self.active != previous or self.hovered != previous_hover), None

    def _button(self, frame, label, box, active=False):
        if self.hovered == label:
            fill,border = (69,73,88),(198,204,218)
        elif active:
            fill,border = (47,52,66),(121,131,153)
        else:
            fill,border = (25,27,32),(76,80,90)
        _panel(frame,box,fill,border)

    def _draw_effects(self, frame, settings):
        _panel(frame,PANELS["Effects"])
        for name,box in EFFECT_TAB_BOXES.items():
            self._button(frame,("tab",name),box,self.effect_tab == name)
            _label(frame,name,box[0]+7,box[1]+20,.42)
        current = settings.page(self.effect_tab)
        self._button(frame,("enabled",None),EFFECT_ENABLED,current.enabled)
        _label(frame,"Enabled",EFFECT_ENABLED[0]+11,EFFECT_ENABLED[1]+19,.45)
        _label(frame,"On" if current.enabled else "Off",EFFECT_ENABLED[2]-36,
               EFFECT_ENABLED[1]+19,.45)
        if self.effect_tab != "Rain":
            for value,name,box in ((True,"Auto",EFFECT_AUTO),(False,"Manual",EFFECT_MANUAL)):
                self._button(frame,("automatic",value),box,current.automatic == value)
                _label(frame,name,box[0]+11,box[1]+19,.45)
        for field,y in self.effect_rows():
            value = getattr(current,field)
            value_label = f"{value[0]}-{value[1]} s" if field == "interval" else f"{value}%"
            _label(frame,field.capitalize(),EFFECT_X+13,y+8,.44)
            width = cv2.getTextSize(value_label,FONT,.43,1)[0][0]
            _label(frame,value_label,EFFECT_X+237-width,y+8,.43)
            minimum,maximum = settings.slider_range(self.effect_tab,field)
            amount = value[0] if field == "interval" else value
            knob = round(TRACK_LEFT+(TRACK_RIGHT-TRACK_LEFT)*(amount-minimum)/(maximum-minimum))
            line_y = y+23
            highlighted = self.hovered == ("slider",field)
            track = (82,87,100) if highlighted else (58,62,69)
            fill = (195,204,226) if highlighted else (135,150,181)
            cv2.line(frame,(TRACK_LEFT,line_y),(TRACK_RIGHT,line_y),track,3,cv2.LINE_AA)
            cv2.line(frame,(TRACK_LEFT,line_y),(knob,line_y),fill,3,cv2.LINE_AA)
            cv2.circle(frame,(knob,line_y),6 if highlighted else 5,(226,231,242),-1,cv2.LINE_AA)

    def draw(self, frame, hotkeys, control, effects=None):
        self.hotkeys_bottom = PANELS["Hotkeys"][1]+13+22*len(hotkeys)
        self._button(frame,"Menu",BUTTON,self.open)
        _label(frame, "Menu", BUTTON[0]+13, BUTTON[1]+22, .53)
        ax, ay = BUTTON[2]-16, BUTTON[1]+17
        direction = -1 if self.open else 1
        cv2.line(frame,(ax-4,ay),(ax,ay+4*direction),(208,209,220),1,cv2.LINE_AA)
        cv2.line(frame,(ax,ay+4*direction),(ax+4,ay),(208,209,220),1,cv2.LINE_AA)
        if not self.open:
            return
        for name, box in ROWS.items():
            if name == "Mode" and control is None:
                continue
            if name == "Effects" and effects is None:
                continue
            self._button(frame,name,box,self.active == name)
            _label(frame, name, box[0]+28, box[1]+23)
            cx, cy = box[0]+14, box[1]+18
            cv2.line(frame,(cx+3,cy-4),(cx-1,cy),(205,207,216),1,cv2.LINE_AA)
            cv2.line(frame,(cx-1,cy),(cx+3,cy+4),(205,207,216),1,cv2.LINE_AA)
        if self.active == "Hotkeys":
            box = PANELS["Hotkeys"]
            _panel(frame, (*box[:3],self.hotkeys_bottom))
            for row, text in enumerate(hotkeys):
                _label(frame, text, box[0]+13, box[1]+22+row*22, .45)
        elif self.active == "Mode":
            box = PANELS["Mode"]
            _panel(frame, box)
            _label(frame,"Control",box[0]+12,box[1]+18,.44)
            for mode, bounds in MODES.items():
                self._button(frame,mode,bounds,control == mode)
                _label(frame,mode,bounds[0]+11,bounds[1]+20)
        elif self.active == "Effects" and effects is not None:
            self._draw_effects(frame,effects)
