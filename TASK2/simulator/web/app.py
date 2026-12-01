"""Web interface nodes: control panel, map visualizer, camera view, sensor plotter."""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from ..core.sim import Simulation
from ..navigation import available_navigation_systems
from .nav_schema import nav_config_schema, public_nav_config

NAV_CONFIG_DIR = Path(__file__).resolve().parents[2] / "nav_configs"
CURRENT_NAV_PATH = NAV_CONFIG_DIR / "_current.json"
FLIGHT_TASK_PATH = NAV_CONFIG_DIR / "flight_task.json"


def _nav_config_path(nav_name: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in nav_name)
    return NAV_CONFIG_DIR / f"{safe}.json"


def _save_current_nav(name: str | None, config: dict) -> None:
    try:
        NAV_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CURRENT_NAV_PATH.write_text(json.dumps({"nav": name, "config": config}, indent=2))
    except Exception:
        pass


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Simulator</title>
<style>
 body{font-family:sans-serif;background:#14141c;color:#ddd;margin:0;padding:12px}
 h1{font-size:18px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
 .col{display:flex;flex-direction:column;gap:14px;min-width:0}
 .panel{background:#1e1e2a;border:1px solid #333;border-radius:8px;padding:10px}
 label{display:block;margin:4px 0;font-size:13px}
 #campanel label{display:inline-block;margin:4px 18px 4px 0;font-size:13px}
 input,select{background:#101018;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px;width:110px}
 button{background:#2d6cdf;color:#fff;border:0;border-radius:5px;padding:6px 12px;cursor:pointer}
 canvas,img{background:#000;border-radius:6px;max-width:100%}
  #status{font-size:12px;color:#8bc}
  .maplayout{display:grid;grid-template-columns:minmax(0,1fr) 160px;gap:8px;align-items:start}
  .mapside{display:flex;flex-direction:column;gap:8px;min-width:150px}
  .mapbuttons{display:flex;flex-wrap:wrap;gap:6px}
  .mapbuttons button{padding:5px 8px;font-size:12px}
</style></head><body>
<h1>UAV camera simulation</h1>
<div class="grid">
 <div class="col">
 <div class="panel" id="panel">
  <b>Control panel</b>
   <label>mode <select id="mode"><option>manual</option><option>simulated</option><option>task</option></select></label>
  <label>sim speed <input id="speed" type="number" step="0.5" value="1"></label>
  <div id="manualOnly">
  <label>target speed <span id="tspeedv">36</span> km/h<br><input type="range" id="tspeed" min="0" max="400" step="1" value="36" style="width:170px"></label>
   <label>target altitude <span id="theightv">300</span> m<br><input type="range" id="theight" min="0.5" max="500" step="0.5" value="300" style="width:170px"></label>
   <label>target yaw <span id="tyawv">0</span>&deg; <button id="yawL">&#9664;</button> <button id="yawR">&#9654;</button></label>
   <label>yaw rate <span id="yawratev">0</span> deg/s <br><input type="range" id="yawrate" min="-30" max="30" step="1" value="0" style="width:170px"></label>
   </div>
  <p><label>wind <input type="checkbox" id="windon" checked></label></p>
  <p><button id="start">Start</button> <button id="pause">Pause</button> <button id="reset">Reset</button></p>
  <div id="status"></div>
 </div>
  <div class="panel"><b>Map visualizer</b><br><div class="maplayout"><canvas id="map" width="620" height="430"></canvas><div class="mapside"><canvas id="wind" width="150" height="150"></canvas><div class="mapbuttons"><button id="setstart">Set starting point</button> <button id="mapzoomout">-</button> <button id="mapzoomin">+</button> <button id="mapreset">reset zoom</button></div></div></div><br><small>scroll to zoom, drag to pan; click "Set starting point" then click the map</small></div>
    <div class="panel" id="taskpanel" style="margin-top:14px">
     <b>Flight task</b>
     <p style="margin-top:8px"><button id="taskaddmode">Add task point</button> <button id="taskeditmode">Edit task points</button> <button id="taskdeletepoint">Delete selected</button> <button id="taskclear">Clear task</button> <span id="taskstatus"></span></p>
     <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:8px">
     <label>task speed <span id="taskspeedv">20</span> m/s<br><input type="range" id="taskspeed" min="0" max="100" step="1" value="20" style="width:100%"></label>
     <label>lookahead min <span id="lookaheadminv">50</span> m<br><input type="range" id="lookaheadmin" min="5" max="120" step="1" value="50" style="width:100%"></label>
     <label>lookahead gain <span id="lookaheadgainv">3</span> s<br><input type="range" id="lookaheadgain" min="0" max="8" step="0.1" value="3" style="width:100%"></label>
     <label>max cross angle <span id="maxcrossv">30</span>&deg;<br><input type="range" id="maxcross" min="0" max="45" step="1" value="30" style="width:100%"></label>
     <label>yaw rate limit <span id="yawratelimitv">15</span> deg/s<br><input type="range" id="yawratelimit" min="1" max="45" step="1" value="15" style="width:100%"></label>
     <label>arrival radius <span id="arrivalv">25</span> m<br><input type="range" id="arrival" min="1" max="100" step="1" value="25" style="width:100%"></label>
     <label>approach radius <span id="approachv">150</span> m<br><input type="range" id="approach" min="10" max="300" step="5" value="150" style="width:100%"></label>
     <label>cross deadband <span id="crossdeadv">1</span> m<br><input type="range" id="crossdead" min="0" max="10" step="0.5" value="1" style="width:100%"></label>
     <label>loop turns <input type="checkbox" id="loopturns"></label>
     <label>loop radius <span id="loopradiusv">50</span> m<br><input type="range" id="loopradius" min="5" max="200" step="5" value="50" style="width:100%"></label>
     <label>min loop turn <span id="loopminturnv">20</span>&deg;<br><input type="range" id="loopminturn" min="0" max="180" step="5" value="20" style="width:100%"></label>
     <label>loop align <span id="loopalignv">25</span>&deg;<br><input type="range" id="loopalign" min="5" max="90" step="1" value="25" style="width:100%"></label>
     <label>loop timeout <span id="looptimeoutv">30</span> s<br><input type="range" id="looptimeout" min="5" max="120" step="1" value="30" style="width:100%"></label>
    </div>
     <label style="margin-top:8px">task JSON <textarea id="taskconfig" rows="5" style="width:100%;box-sizing:border-box;background:#101018;color:#ddd;border:1px solid #444;border-radius:4px;padding:6px"></textarea></label>
     <p style="margin-top:8px"><button id="taskapply">Apply task</button> <button id="tasksave">Save task</button></p>
    </div>
 </div>
 <div class="col">
 <div class="panel"><b>Camera view</b><br><img id="cam" width="620"></div>
  <div class="panel"><b>Position plotter</b><br><canvas id="plots" width="620" height="680"></canvas></div>
 </div>
</div>
<div class="panel" id="campanel" style="margin-top:14px">
 <b>Camera parameters</b>
 <label>shutter <select id="shutter"><option value="global">global</option><option value="rolling">rolling</option></select></label>
  <label>fov_x <span id="fovxv">70</span>&deg; <input type="range" id="fovx" min="30" max="120" step="5" value="70"></label>
  <label>fov_y <span id="fovyv">54</span>&deg; <input type="range" id="fovy" min="30" max="120" step="5" value="54"></label>
   <label id="rollLabel">rolling readout <span id="rollv">0.007</span> s <input type="range" id="roll" min="0" max="0.3" step="0.001" value="0.007"></label>
  <label>exposure / motion blur <span id="blurv">0.007</span> s <input type="range" id="blur" min="0" max="0.3" step="0.001" value="0.007"></label>
  <label>sensor noise &sigma; <span id="noisev">2</span> <input type="range" id="noise" min="0" max="10" step="0.5" value="2"></label>
  <label>camera fps <span id="camfpsv">30</span> fps <input type="range" id="camfps" min="1" max="120" step="1" value="30"></label>
</div>
<div class="panel" id="flightpanel" style="margin-top:14px">
 <b>Flight model (attitude severity)</b>
  <label>max bank <span id="maxrollv">30</span>&deg; <input type="range" id="maxroll" min="0" max="80" step="1" value="30"></label>
 <label>max pitch <span id="maxpitchv">20</span>&deg; <input type="range" id="maxpitch" min="0" max="45" step="1" value="20"></label>
 <label>turn response &tau; <span id="turntauv">1.5</span> s <input type="range" id="turntau" min="0.2" max="4" step="0.1" value="1.5"></label>
</div>
<div class="panel" id="sensorpanel" style="margin-top:14px">
 <b>Sensor error model</b>
 <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:8px">
  <label>accel noise <span id="accelnoisev">0.02</span> m/s²<br><input type="range" id="accelnoise" min="0" max="1" step="0.005" value="0.02" style="width:100%"></label>
  <label>gyro noise <span id="gyronoisev">0.005</span> rad/s<br><input type="range" id="gyronoise" min="0" max="0.2" step="0.001" value="0.005" style="width:100%"></label>
  <label>baro noise <span id="baronoisev">0.5</span> m<br><input type="range" id="baronoise" min="0" max="10" step="0.1" value="0.5" style="width:100%"></label>
  <label>mag noise <span id="magnosev">1.0</span><br><input type="range" id="magnose" min="0" max="10" step="0.1" value="1.0" style="width:100%"></label>
  <label>mag bias <span id="magbiasv">1.5</span> deg<br><input type="range" id="magbias" min="-10" max="10" step="0.1" value="1.5" style="width:100%"></label>
  <label>mag declination <span id="magdeclv">0</span> deg<br><input type="range" id="magdecl" min="-180" max="180" step="1" value="0" style="width:100%"></label>
  <label>mag dip <span id="magdipv">0</span> deg<br><input type="range" id="magdip" min="-90" max="90" step="1" value="0" style="width:100%"></label>
  <label>mag fixed offset <span id="magoffsetv">1.5</span> deg<br><input type="range" id="magoffset" min="0" max="10" step="0.1" value="1.5" style="width:100%"></label>
  <label>baro terrain bias max <span id="barobiasmaxv">0</span> m<br><input type="range" id="barobiasmax" min="0" max="30" step="1" value="0" style="width:100%"></label>
  <label>baro bias random walk <span id="barobiasrwv">0.3</span> m/√s<br><input type="range" id="barobiasrw" min="0" max="2" step="0.05" value="0.3" style="width:100%"></label>
   <label>baro elevation map <input id="barodem" value="" style="width:100%"></label>
   <label>GT output <input type="checkbox" id="gtout" checked></label>
   <label>Auto-disable GT after <span id="gtautov">0</span> s (0 off)<br><input type="range" id="gtauto" min="0" max="600" step="1" value="0" style="width:100%"></label>
  </div>
</div>
<div class="panel" id="navpanel" style="margin-top:14px">
 <b>Navigation system</b>
 <label>nav <select id="navsel"></select> <button id="navset">Apply</button> <button id="navsave">Save config</button> <button id="navload">Load saved</button> <button id="navdefaults">Defaults</button> <span id="navstatus"></span></label>
 <div id="navsettings" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:8px"></div>
 <label style="margin-top:8px">nav config JSON <textarea id="navconfig" rows="5" style="width:100%;box-sizing:border-box;background:#101018;color:#ddd;border:1px solid #444;border-radius:4px;padding:6px"></textarea></label>
</div>
<div class="panel" id="inputpanel" style="margin-top:14px">
 <b>Input source</b>
 <div id="inputstatus"></div>
</div>
<script>
const $=id=>document.getElementById(id);
const mapCanvas=$('map');
let yaw=0;
function showVals(){$('tspeedv').textContent=$('tspeed').value;$('theightv').textContent=$('theight').value;$('tyawv').textContent=yaw;}
async function control(body){await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
$('start').onclick=()=>control({start:true,mode:$('mode').value,speed:+$('speed').value,target_speed:+$('tspeed').value/3.6,target_height:+$('theight').value,target_yaw_deg:yaw});
$('pause').onclick=()=>control({start:false});
$('reset').onclick=()=>control({reset:true});
$('mode').onchange=e=>{control({mode:e.target.value});applyMode();};
function applyMode(){const mode=$('mode').value;$('manualOnly').style.display=mode==='manual'?'':'none';$('taskpanel').style.display=mode==='task'?'':'none';if(mode!=='task'){addTaskMode=false;taskEditMode=false;selectedTaskPoint=-1;taskDrag=null;}taskAddModeUI();taskEditModeUI();}
(async function(){const s=await(await fetch('/api/state')).json();$('mode').value=s.mode||'simulated';$('speed').value=s.speed||1;if(s.target_speed!==undefined){$('tspeed').value=Math.max(0,Math.min(400,Math.round(s.target_speed*3.6)));}
if(s.target_height!==undefined){$('theight').value=Math.max(0.5,Math.min(500,s.target_height));}
showVals();applyMode();})();
$('speed').onchange=e=>control({speed:+e.target.value});
$('windon').onchange=e=>fetch('/api/wind',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({on:e.target.checked})});
(async function(){const w=await(await fetch('/api/wind')).json();$('windon').checked=w.on;})();
$('tspeed').oninput=e=>{showVals();control({target_speed:+e.target.value/3.6});};
$('theight').oninput=e=>{showVals();control({target_height:+e.target.value});};
function nudge(d){yaw=((yaw+d+180)%360)-180;showVals();control({target_yaw_deg:yaw});}
$('yawL').onclick=()=>nudge(-5);
$('yawR').onclick=()=>nudge(5);
$('yawrate').oninput=e=>{$('yawratev').textContent=e.target.value;control({yaw_rate_deg:+e.target.value});};
async function camera(body){await fetch('/api/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
$('shutter').onchange=e=>{camera({shutter:e.target.value});applyCamMode();};
function applyCamMode(){$('rollLabel').style.display=$('shutter').value==='rolling'?'':'none';}
applyCamMode();
$('fovx').oninput=e=>{$('fovxv').textContent=e.target.value;camera({fov_x_deg:+e.target.value});};
$('fovy').oninput=e=>{$('fovyv').textContent=e.target.value;camera({fov_y_deg:+e.target.value});};
$('roll').oninput=e=>{$('rollv').textContent=e.target.value;camera({rolling_severity:+e.target.value});};
$('blur').oninput=e=>{$('blurv').textContent=e.target.value;camera({motion_blur:+e.target.value});};
$('noise').oninput=e=>{$('noisev').textContent=e.target.value;camera({noise:+e.target.value});};
$('camfps').oninput=e=>{$('camfpsv').textContent=e.target.value;camera({camera_fps:+e.target.value});};
(async function(){const c=await(await fetch('/api/camera')).json();const t3=v=>(+v).toFixed(3);$('shutter').value=c.shutter;$('fovx').value=c.fov_x_deg;$('fovxv').textContent=c.fov_x_deg;$('fovy').value=c.fov_y_deg;$('fovyv').textContent=c.fov_y_deg;$('roll').value=c.rolling_severity;$('rollv').textContent=t3(c.rolling_severity);$('blur').value=c.motion_blur;$('blurv').textContent=t3(c.motion_blur);$('noise').value=c.noise;$('noisev').textContent=c.noise;$('camfps').value=c.camera_fps;$('camfpsv').textContent=c.camera_fps;applyCamMode();})();
async function flight(body){await fetch('/api/flight',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
$('maxroll').oninput=e=>{$('maxrollv').textContent=e.target.value;flight({max_roll_deg:+e.target.value});};
$('maxpitch').oninput=e=>{$('maxpitchv').textContent=e.target.value;flight({max_pitch_deg:+e.target.value});};
$('turntau').oninput=e=>{$('turntauv').textContent=e.target.value;flight({turn_tau:+e.target.value});};
(async function(){const f=await(await fetch('/api/flight')).json();$('maxroll').value=f.max_roll_deg;$('maxrollv').textContent=f.max_roll_deg;$('maxpitch').value=f.max_pitch_deg;$('maxpitchv').textContent=f.max_pitch_deg;$('turntau').value=f.turn_tau;$('turntauv').textContent=f.turn_tau;})();
let taskSettings={points:[],speed:20,lookahead_min:50,lookahead_gain:3,max_cross_angle_deg:30,yaw_rate_limit_deg:15,arrival_radius_m:100,approach_radius_m:150,min_speed_factor:1.0,cross_deadband_m:1,loop_turns:false,loop_radius_m:0,turn_radius_m:0,max_bank_deg:30,max_angular_speed:0.3,loop_min_turn_deg:20,loop_align_deg:25,loop_timeout_s:30};
let addTaskMode=false;
let taskEditMode=false;
let selectedTaskPoint=-1;
let taskDrag=null;
let lastTaskPath=[];
function setTaskConfig(cfg){taskSettings={...taskSettings,...(cfg||{})};$('taskconfig').value=JSON.stringify(taskSettings,null,2);$('taskspeed').value=taskSettings.speed;$('taskspeedv').textContent=taskSettings.speed;$('lookaheadmin').value=taskSettings.lookahead_min;$('lookaheadminv').textContent=taskSettings.lookahead_min;$('lookaheadgain').value=taskSettings.lookahead_gain;$('lookaheadgainv').textContent=taskSettings.lookahead_gain;$('maxcross').value=taskSettings.max_cross_angle_deg;$('maxcrossv').textContent=taskSettings.max_cross_angle_deg;$('yawratelimit').value=taskSettings.yaw_rate_limit_deg;$('yawratelimitv').textContent=taskSettings.yaw_rate_limit_deg;$('arrival').value=taskSettings.arrival_radius_m;$('arrivalv').textContent=taskSettings.arrival_radius_m;$('approach').value=taskSettings.approach_radius_m;$('approachv').textContent=taskSettings.approach_radius_m;$('crossdead').value=taskSettings.cross_deadband_m;$('crossdeadv').textContent=taskSettings.cross_deadband_m;$('loopturns').checked=Boolean(taskSettings.loop_turns);$('loopradius').value=taskSettings.loop_radius_m;$('loopradiusv').textContent=taskSettings.loop_radius_m;$('loopminturn').value=taskSettings.loop_min_turn_deg;$('loopminturnv').textContent=taskSettings.loop_min_turn_deg;$('loopalign').value=taskSettings.loop_align_deg;$('loopalignv').textContent=taskSettings.loop_align_deg;$('looptimeout').value=taskSettings.loop_timeout_s;$('looptimeoutv').textContent=taskSettings.loop_timeout_s;}
function taskStatusText(st){if(!st)return 'no task';const pts=(st.points||[]).length;const cross=st.cross_track_m===null||st.cross_track_m===undefined?'-':Number(st.cross_track_m).toFixed(1);const dist=st.distance_to_next_m===null||st.distance_to_next_m===undefined?'-':Number(st.distance_to_next_m).toFixed(1);return `pts=${pts} seg=${st.segment}/${st.segment_count} cross=${cross}m next=${dist}m src=${st.control_source||'-'}`;}
async function loadTask(){const r=await(await fetch('/api/flight_task')).json();const st=r.task||{};setTaskConfig({points:st.points||[],speed:st.speed??20,lookahead_min:st.lookahead_min??50,lookahead_gain:st.lookahead_gain??3,max_cross_angle_deg:st.max_cross_angle_deg??30,yaw_rate_limit_deg:st.yaw_rate_limit_deg??15,arrival_radius_m:st.arrival_radius_m??100,approach_radius_m:st.approach_radius_m??150,min_speed_factor:st.min_speed_factor??1.0,cross_deadband_m:st.cross_deadband_m??1,loop_turns:st.loop_turns??false,loop_radius_m:st.loop_radius_m??0,turn_radius_m:st.turn_radius_m??0,max_bank_deg:st.max_bank_deg??30,max_angular_speed:st.max_angular_speed??0.3,loop_min_turn_deg:st.loop_min_turn_deg??20,loop_align_deg:st.loop_align_deg??25,loop_timeout_s:st.loop_timeout_s??30});$('taskstatus').textContent=taskStatusText(st);if(r.mode)$('mode').value=r.mode;}
async function taskPost(body){const r=await(await fetch('/api/flight_task',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();const st=r.task||{};$('taskstatus').textContent=taskStatusText(st);if(r.mode)$('mode').value=r.mode;return st;}
$('taskspeed').oninput=e=>{taskSettings.speed=+e.target.value;$('taskspeedv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({speed:taskSettings.speed});};
$('lookaheadmin').oninput=e=>{taskSettings.lookahead_min=+e.target.value;$('lookaheadminv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({lookahead_min:taskSettings.lookahead_min});};
$('lookaheadgain').oninput=e=>{taskSettings.lookahead_gain=+e.target.value;$('lookaheadgainv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({lookahead_gain:taskSettings.lookahead_gain});};
$('maxcross').oninput=e=>{taskSettings.max_cross_angle_deg=+e.target.value;$('maxcrossv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({max_cross_angle_deg:taskSettings.max_cross_angle_deg});};
$('yawratelimit').oninput=e=>{taskSettings.yaw_rate_limit_deg=+e.target.value;$('yawratelimitv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({yaw_rate_limit_deg:taskSettings.yaw_rate_limit_deg});};
$('arrival').oninput=e=>{taskSettings.arrival_radius_m=+e.target.value;$('arrivalv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({arrival_radius_m:taskSettings.arrival_radius_m});};
$('approach').oninput=e=>{taskSettings.approach_radius_m=+e.target.value;$('approachv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({approach_radius_m:taskSettings.approach_radius_m});};
$('crossdead').oninput=e=>{taskSettings.cross_deadband_m=+e.target.value;$('crossdeadv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({cross_deadband_m:taskSettings.cross_deadband_m});};
$('loopturns').onchange=e=>{taskSettings.loop_turns=e.target.checked;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({loop_turns:taskSettings.loop_turns});};
$('loopradius').oninput=e=>{taskSettings.loop_radius_m=+e.target.value;$('loopradiusv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({loop_radius_m:taskSettings.loop_radius_m});};
$('loopminturn').oninput=e=>{taskSettings.loop_min_turn_deg=+e.target.value;$('loopminturnv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({loop_min_turn_deg:taskSettings.loop_min_turn_deg});};
$('loopalign').oninput=e=>{taskSettings.loop_align_deg=+e.target.value;$('loopalignv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({loop_align_deg:taskSettings.loop_align_deg});};
$('looptimeout').oninput=e=>{taskSettings.loop_timeout_s=+e.target.value;$('looptimeoutv').textContent=e.target.value;$('taskconfig').value=JSON.stringify(taskSettings,null,2);taskPost({loop_timeout_s:taskSettings.loop_timeout_s});};
$('taskconfig').onchange=()=>{try{taskSettings=JSON.parse($('taskconfig').value||'{}');setTaskConfig(taskSettings);}catch(e){$('taskstatus').textContent='bad task JSON';}};
$('taskapply').onclick=async()=>{try{taskSettings=JSON.parse($('taskconfig').value||'{}');}catch(e){$('taskstatus').textContent='bad task JSON';return;} await taskPost({...taskSettings,mode:'task'});};
$('tasksave').onclick=async()=>{let cfg={};try{cfg=JSON.parse($('taskconfig').value||'{}');}catch(e){$('taskstatus').textContent='bad task JSON';return;} const r=await(await fetch('/api/flight_task/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...cfg,mode:'task'})})).json(); $('taskstatus').textContent=r.ok?`saved task ${r.in_bounds?'(in bounds)':'(out of bounds)'}`:(r.error||'save failed');};
$('taskclear').onclick=async()=>{const r=await(await fetch('/api/flight_task',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({clear:true})})).json();setTaskConfig({points:[]});selectedTaskPoint=-1;taskDrag=null;lastTaskPath=[];taskEditModeUI();$('taskstatus').textContent='task cleared';};
function taskAddModeUI(){const b=$('taskaddmode'); if(!b)return; b.textContent=addTaskMode?'Cancel add point':'Add task point'; mapCanvas.style.cursor=addTaskMode?'crosshair':(taskEditMode?'move':'');}
function taskEditModeUI(){const b=$('taskeditmode'); if(!b)return; b.textContent=taskEditMode?'Cancel edit points':'Edit task points'; const d=$('taskdeletepoint'); if(d)d.disabled=selectedTaskPoint<0; if(!addTaskMode)mapCanvas.style.cursor=taskEditMode?'move':'';}
$('taskaddmode').onclick=()=>{addTaskMode=!addTaskMode;if(addTaskMode){taskEditMode=false;selectedTaskPoint=-1;}taskAddModeUI();taskEditModeUI();};
$('taskeditmode').onclick=()=>{taskEditMode=!taskEditMode;if(taskEditMode)addTaskMode=false;selectedTaskPoint=-1;taskAddModeUI();taskEditModeUI();};
$('taskdeletepoint').onclick=async()=>{if(selectedTaskPoint<0)return;const r=await(await fetch('/api/flight_task/delete_point',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:selectedTaskPoint})})).json();if(!r.ok){$('taskstatus').textContent=r.error||'delete failed';return;}const st=r.task||{};setTaskConfig({points:st.points||[]});selectedTaskPoint=-1;$('taskstatus').textContent=taskStatusText(st);taskEditModeUI();};
async function addTaskPointFromMap(col,row){const r=await(await fetch('/api/flight_task/add_point',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({col,row,w:lastMapData.w,h:lastMapData.h})})).json();const st=r.task||{};setTaskConfig({points:st.points||[]});$('taskstatus').textContent=taskStatusText(st);addTaskMode=false;taskAddModeUI();}
loadTask();
async function pollTaskStatus(){const r=await(await fetch('/api/flight_task')).json();$('taskstatus').textContent=taskStatusText(r.task||{});if(r.mode)$('mode').value=r.mode;}
setInterval(pollTaskStatus,500);
async function sensorConfig(body){await fetch('/api/sensors/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
$('accelnoise').oninput=e=>{$('accelnoisev').textContent=e.target.value;sensorConfig({accel_noise:+e.target.value});};
$('gyronoise').oninput=e=>{$('gyronoisev').textContent=e.target.value;sensorConfig({gyro_noise:+e.target.value});};
$('baronoise').oninput=e=>{$('baronoisev').textContent=e.target.value;sensorConfig({baro_noise:+e.target.value});};
$('magnose').oninput=e=>{$('magnosev').textContent=e.target.value;sensorConfig({mag_noise:+e.target.value});};
$('magbias').oninput=e=>{$('magbiasv').textContent=e.target.value;sensorConfig({mag_bias_deg:+e.target.value});};
$('magdecl').oninput=e=>{$('magdeclv').textContent=e.target.value;sensorConfig({mag_declination_deg:+e.target.value});};
$('magdip').oninput=e=>{$('magdipv').textContent=e.target.value;sensorConfig({mag_dip_deg:+e.target.value});};
$('magoffset').oninput=e=>{$('magoffsetv').textContent=e.target.value;sensorConfig({mag_offset_deg:+e.target.value});};
$('barobiasmax').oninput=e=>{$('barobiasmaxv').textContent=e.target.value;sensorConfig({baro_bias_max_m:+e.target.value});};
$('barobiasrw').oninput=e=>{$('barobiasrwv').textContent=e.target.value;sensorConfig({baro_bias_rw:+e.target.value});};
$('barodem').onchange=e=>sensorConfig({baro_elevation_map:e.target.value||null});
$('gtout').onchange=e=>sensorConfig({gt_output_enabled:e.target.checked});
$('gtauto').oninput=e=>{$('gtautov').textContent=e.target.value;sensorConfig({gt_auto_disable_after:+e.target.value});};
(async function(){const s=await(await fetch('/api/sensors/config')).json();$('accelnoise').value=s.accel_noise;$('accelnoisev').textContent=s.accel_noise;$('gyronoise').value=s.gyro_noise;$('gyronoisev').textContent=s.gyro_noise;$('baronoise').value=s.baro_noise;$('baronoisev').textContent=s.baro_noise;$('magnose').value=s.mag_noise;$('magnosev').textContent=s.mag_noise;$('magbias').value=s.mag_bias_deg;$('magbiasv').textContent=s.mag_bias_deg;$('magdecl').value=s.mag_declination_deg;$('magdeclv').textContent=s.mag_declination_deg;$('magdip').value=s.mag_dip_deg;$('magdipv').textContent=s.mag_dip_deg;$('magoffset').value=s.mag_offset_deg;$('magoffsetv').textContent=s.mag_offset_deg;$('barobiasmax').value=s.baro_bias_max_m;$('barobiasmaxv').textContent=s.baro_bias_max_m;$('barobiasrw').value=s.baro_bias_rw;$('barobiasrwv').textContent=s.baro_bias_rw;$('barodem').value=s.baro_elevation_map||'';$('gtout').checked=!!s.gt_output_enabled;$('gtauto').value=s.gt_auto_disable_after||0;$('gtautov').textContent=s.gt_auto_disable_after||0;})();
let navSchema={};
let navSettings={};
function navValueFromControl(field,def){if(field.kind==='checkbox')return def.checked;const v=field.kind==='select'?def.value:def.value;const n=Number(v);return Number.isFinite(n)&&field.kind==='slider'?n:v;}
function setNavConfig(cfg){navSettings={...cfg};$('navconfig').value=JSON.stringify(navSettings,null,2);}
function renderNavSettings(){const box=$('navsettings');box.innerHTML='';for(const [key,field] of Object.entries(navSchema)){const val=navSettings[key] ?? field.default;const label=document.createElement('label');label.style.display='block';const title=document.createElement('span');title.textContent=key;title.style.display='block';title.style.fontSize='12px';label.appendChild(title);let control;if(field.kind==='checkbox'){control=document.createElement('input');control.type='checkbox';control.checked=Boolean(val);control.onchange=e=>{navSettings[key]=e.target.checked;setNavConfig(navSettings);};}else if(field.kind==='select'){control=document.createElement('select');for(const opt of (field.options||[])){const o=document.createElement('option');o.value=opt;o.textContent=opt;control.appendChild(o);}control.value=String(val);control.onchange=e=>{navSettings[key]=e.target.value;setNavConfig(navSettings);};}else if(field.kind==='slider'){const span=document.createElement('span');span.textContent=String(val);span.style.fontSize='12px';label.appendChild(span);control=document.createElement('input');control.type='range';control.min=field.min ?? 0;control.max=field.max ?? 100;control.step=field.step ?? 1;control.value=val;control.style.width='100%';control.oninput=e=>{span.textContent=e.target.value;navSettings[key]=Number(e.target.value);$('navconfig').value=JSON.stringify(navSettings,null,2);};}else{control=document.createElement('input');control.value=String(val);control.style.width='100%';control.onchange=e=>{navSettings[key]=e.target.value;setNavConfig(navSettings);};}label.appendChild(control);box.appendChild(label);}}
async function loadNav(preferred){const n=await(await fetch('/api/nav')).json();const sel=$('navsel');sel.innerHTML='';const opts=['', ...n.available];for(const name of opts){const o=document.createElement('option');o.value=name;o.textContent=name||'none';if(name===(preferred||n.current))o.selected=true;sel.appendChild(o);} const nav=preferred||n.current; const s=await(await fetch(`/api/nav/schema?nav=${encodeURIComponent(nav||'')}`)).json(); navSchema=s.schema||{}; setNavConfig(n.config||{}); renderNavSettings(); $('navstatus').textContent=n.current?`active: ${n.current}`:'none';}
 $('navsel').onchange=async e=>{const nav=e.target.value||null; const s=await(await fetch(`/api/nav/schema?nav=${encodeURIComponent(nav||'')}`)).json(); navSchema=s.schema||{}; setNavConfig(s.config||{}); renderNavSettings(); await fetch('/api/nav',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nav,config:navSettings})}); loadNav(nav);};
$('navconfig').onchange=()=>{try{navSettings=JSON.parse($('navconfig').value||'{}');renderNavSettings();}catch(e){$('navstatus').textContent='bad JSON';}};
$('navset').onclick=async()=>{let cfg={};try{cfg=JSON.parse($('navconfig').value||'{}');}catch(e){$('navstatus').textContent='bad JSON';return;} await fetch('/api/nav',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nav:$('navsel').value||null,config:cfg})}); loadNav();};
$('navsave').onclick=async()=>{let cfg={};try{cfg=JSON.parse($('navconfig').value||'{}');}catch(e){$('navstatus').textContent='bad JSON';return;} const r=await(await fetch('/api/nav/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nav:$('navsel').value||'',config:cfg})})).json(); $('navstatus').textContent=`saved ${r.path||''}`;};
$('navload').onclick=async()=>{const nav=$('navsel').value||''; const r=await(await fetch(`/api/nav/saved?nav=${encodeURIComponent(nav)}`)).json(); if(r.config){setNavConfig(r.config);renderNavSettings();$('navstatus').textContent=`loaded ${r.path||''}`;}else{$('navstatus').textContent='no saved config';}};
$('navdefaults').onclick=()=>{const cfg={};for(const [key,field] of Object.entries(navSchema))cfg[key]=field.default; setNavConfig(cfg); renderNavSettings(); $('navstatus').textContent='defaults loaded';};
loadNav();
async function loadInput(){const i=await(await fetch('/api/input')).json();$('inputstatus').textContent=`${i.mode} gsd=${i.gsd.toFixed(3)}m geotiff=${i.geotiff}`;}
loadInput();
let lastState=null;
async function pollState(){const s=await(await fetch('/api/state')).json();lastState=s;$('status').textContent=`t=${s.sim_time.toFixed(1)}s mode=${s.mode} speed=${s.speed} nav=${s.nav||'none'}${s.flight_task_complete?' task=complete':''} pos=${s.gt.map(v=>v.toFixed(1)).join(' ')}`;}
let mapImg=null;
let lastMapData=null;
let mapView={cx:0,cy:0,zoom:1,fit:1,initialized:false,drag:null};
function mapOverviewFromCanvas(c,d,mx,my){const s=mapView.zoom*mapView.fit;return [mapView.cx+(mx-c.width/2)/s,mapView.cy+(my-c.height/2)/s];}
function clampMapView(d){if(!d)return;mapView.zoom=Math.min(20,Math.max(1,mapView.zoom));mapView.cx=Math.min(d.w,Math.max(0,mapView.cx));mapView.cy=Math.min(d.h,Math.max(0,mapView.cy));}
function setMapZoom(nz,mx,my,c,d){if(!d)return;const [ox,oy]=mapOverviewFromCanvas(c,d,mx,my);mapView.zoom=Math.min(20,Math.max(1,nz));const s=mapView.zoom*mapView.fit;mapView.cx=ox-(mx-c.width/2)/s;mapView.cy=oy-(my-c.height/2)/s;clampMapView(d);}
async function pollMap(){if(!mapImg){mapImg=new Image();mapImg.src='/api/map/image';await new Promise(r=>{mapImg.onload=r;});}const d=await(await fetch('/api/map')).json();lastMapData=d;const c=$('map'),x=c.getContext('2d');if(!mapView.initialized){mapView.cx=d.w/2;mapView.cy=d.h/2;mapView.zoom=1;mapView.initialized=true;}mapView.fit=Math.min(c.width/d.w,c.height/d.h);const s=mapView.zoom*mapView.fit;x.clearRect(0,0,c.width,c.height);x.save();x.translate(c.width/2,c.height/2);x.scale(s,s);x.translate(-mapView.cx,-mapView.cy);x.drawImage(mapImg,0,0,d.w,d.h);x.strokeStyle='#4f8';x.lineWidth=1/s;x.beginPath();d.trail.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]);});x.stroke();if(d.est_trail&&d.est_trail.length){x.strokeStyle='#f44';x.lineWidth=2/s;x.beginPath();d.est_trail.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]);});x.stroke();const el=d.est_trail[d.est_trail.length-1];x.fillStyle='#f44';x.beginPath();x.arc(el[0],el[1],4/s,0,7);x.fill();}lastTaskPath=d.task_path||[];
if(lastTaskPath.length){const drawPath=lastTaskPath.map((p,i)=>taskDrag&&taskDrag.index===i?[taskDrag.col,taskDrag.row]:p);x.strokeStyle='#0cf';x.lineWidth=2/s;x.setLineDash([8/s,6/s]);x.beginPath();drawPath.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]);});x.stroke();x.setLineDash([]);drawPath.forEach((p,i)=>{x.fillStyle=i===selectedTaskPoint?'#fc0':'#0cf';x.beginPath();x.arc(p[0],p[1],4/s,0,7);x.fill();if(i===selectedTaskPoint){x.strokeStyle='#fff';x.lineWidth=1.5/s;x.beginPath();x.arc(p[0],p[1],8/s,0,7);x.stroke();}x.fillStyle='#fff';x.font=`${10/s}px sans-serif`;x.fillText(String(i),p[0]+5/s,p[1]-5/s);});if(d.task_target){x.strokeStyle='#0cf';x.lineWidth=1/s;x.beginPath();x.arc(d.task_target[0],d.task_target[1],7/s,0,7);x.stroke();}}if(d.nav_overlays&&d.nav_overlays.length){d.nav_overlays.forEach(o=>{const color=o.color||'#00ff88';const coords=o.coords||[];if(!coords.length)return;const style=o.style||{};const width=(Number(style.width)||2)/s;if(o.type==='line'){x.strokeStyle=color;x.lineWidth=width;if(style.dashed)x.setLineDash([8/s,6/s]);x.beginPath();coords.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]);});x.stroke();x.setLineDash([]);}else if(o.type==='polygon'){x.strokeStyle=color;x.fillStyle=color;x.lineWidth=width;x.beginPath();coords.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]);});x.closePath();if(style.fill!==false){x.globalAlpha=0.2;x.fill();x.globalAlpha=1;}x.stroke();}else if(o.type==='point'){const p=coords[0];x.fillStyle=color;x.beginPath();x.arc(p[0],p[1],Math.max(3,Number(style.radius)||4)/s,0,7);x.fill();}if(o.label){x.fillStyle='#fff';x.font=`${10/s}px sans-serif`;x.fillText(o.label,coords[0][0]+5/s,coords[0][1]-5/s);}});}const last=d.trail[d.trail.length-1];if(last){x.fillStyle='#f33';x.beginPath();x.arc(last[0],last[1],4/s,0,7);x.fill();if(lastState){const yaw=lastState.target_yaw,dx=Math.cos(yaw),dy=-Math.sin(yaw),L=18/s;x.strokeStyle='#ff0';x.lineWidth=2/s;x.beginPath();x.moveTo(last[0],last[1]);x.lineTo(last[0]+dx*L,last[1]+dy*L);x.stroke();x.beginPath();x.moveTo(last[0]+dx*L,last[1]+dy*L);x.lineTo(last[0]+dx*L-4*dx/s+3*dy/s,last[1]+dy*L-4*dy/s-3*dx/s);x.moveTo(last[0]+dx*L,last[1]+dy*L);x.lineTo(last[0]+dx*L-4*dx/s-3*dy/s,last[1]+dy*L-4*dy/s+3*dx/s);x.stroke();}}x.restore();drawWind();}
function drawWind(){const c=$('wind'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);const cx=c.width/2,cy=c.height/2,R=62;x.strokeStyle='#888';x.lineWidth=1;x.beginPath();x.arc(cx,cy,R,0,7);x.stroke();x.fillStyle='#aaa';x.font='10px sans-serif';x.textAlign='center';x.textBaseline='middle';for(let d=0;d<360;d+=30){const a=(d-90)*Math.PI/180;x.beginPath();x.moveTo(cx+Math.cos(a)*R,cy+Math.sin(a)*R);x.lineTo(cx+Math.cos(a)*(R-4),cy+Math.sin(a)*(R-4));x.stroke();if(d%90===0)x.fillText(d,cx+Math.cos(a)*(R-12),cy+Math.sin(a)*(R-12));}if(lastState&&lastState.wind){const w=lastState.wind,a=(w.dir_deg-90)*Math.PI/180,L=Math.min(R-8,8+w.speed*3.5),ex=cx+Math.cos(a)*L,ey=cy+Math.sin(a)*L;x.strokeStyle='#4af';x.fillStyle='#4af';x.lineWidth=2;x.beginPath();x.moveTo(cx-Math.cos(a)*8,cy-Math.sin(a)*8);x.lineTo(ex,ey);x.stroke();x.beginPath();x.moveTo(ex,ey);x.lineTo(ex-6*Math.cos(a-0.4),ey-6*Math.sin(a-0.4));x.moveTo(ex,ey);x.lineTo(ex-6*Math.cos(a+0.4),ey-6*Math.sin(a+0.4));x.stroke();x.lineWidth=1;x.fillText(w.speed.toFixed(1)+' m/s',cx,cy+R-14);}}
function startCam(){$('cam').src='/api/stream?t='+Date.now();}
async function pollSensors(){const h=await(await fetch('/api/sensors')).json();const c=$('plots'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);const left=58,right=10,top=8,bottom=22;const plotW=Math.max(10,c.width-left-right),plotH=Math.max(10,c.height-top-bottom);const bands=[['lat','deg',[['GT',d=>d.lat,'#4f8'],['nav',d=>d.nav_lat,'#f44']]],['lon','deg',[['GT',d=>d.lon,'#4f8'],['nav',d=>d.nav_lon,'#f44']]],['alt','m',[['GT',d=>d.alt,'#4f8']]],['conf','',[['nav',d=>d.nav_conf,'#fc0']]]];function fmt(v,unit){if(unit==='deg')return v.toFixed(5);return v.toFixed(1);}bands.forEach(([name,unit,lines],si)=>{if(!h.length)return;const vals=[];lines.forEach(([,f])=>{for(const d of h){const v=f(d);if(v!=null&&Number.isFinite(v))vals.push(v);}});if(!vals.length)return;const mn=Math.min(...vals),mx=Math.max(...vals),span=(mx-mn)||1;const bandH=plotH/bands.length,y0=top+si*bandH;for(let g=0;g<=2;g++){const val=mn+span*g/2;const py=y0+bandH-12-(val-mn)/span*(bandH-24);x.strokeStyle='#333';x.lineWidth=1;x.beginPath();x.moveTo(left,py);x.lineTo(left+plotW,py);x.stroke();x.fillStyle='#777';x.fillText(fmt(val,unit),2,py+3);}for(let g=0;g<=5;g++){const px=left+plotW*g/5;x.strokeStyle='#222';x.lineWidth=1;x.beginPath();x.moveTo(px,y0);x.lineTo(px,y0+bandH);x.stroke();}lines.forEach(([label,f,col],li)=>{x.strokeStyle=col;x.lineWidth=1.5;x.beginPath();let started=false;for(let i=0;i<h.length;i++){const v=f(h[i]);if(v==null||!Number.isFinite(v)){started=false;continue;}const px=left+i/Math.max(1,h.length-1)*plotW;const py=y0+bandH-12-(v-mn)/span*(bandH-24);if(!started)x.moveTo(px,py);else x.lineTo(px,py);started=true;}x.stroke();x.fillStyle=col;x.fillText(label,left+4,y0+12+li*12);});x.fillStyle='#aaa';x.fillText(`${name} (${unit})`,left+plotW-70,y0+12);});if(h.length){const t0=h[0].t||0,t1=h[h.length-1].t||0;for(let g=0;g<=5;g++){const t=t0+(t1-t0)*g/5;x.fillStyle='#777';x.fillText(t.toFixed(0)+'s',left+plotW*g/5-12,c.height-6);}}}
let busy={map:false,sens:false};
async function pollMapGuarded(){if(busy.map)return;busy.map=true;try{await pollMap();}finally{busy.map=false;}}
async function pollSensorsGuarded(){if(busy.sens)return;busy.sens=true;try{await pollSensors();}finally{busy.sens=false;}}
let setStartMode=false;
function setStartModeUI(){const b=$('setstart'); if(!b)return; b.textContent=setStartMode?'Cancel set start':'Set starting point'; mapCanvas.style.cursor=setStartMode?'crosshair':'';}
$('setstart').onclick=()=>{setStartMode=!setStartMode;setStartModeUI();};
async function setStartFromMapEvent(e){if(!lastMapData)return false;const r=mapCanvas.getBoundingClientRect();const [col,row]=mapOverviewFromCanvas(mapCanvas,lastMapData,e.clientX-r.left,e.clientY-r.top);await fetch('/api/start_position',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({col,row,w:lastMapData.w,h:lastMapData.h})});setStartMode=false;setStartModeUI();return true;}
function taskPointHit(col,row){if(!lastTaskPath.length||!lastMapData)return -1;const s=mapView.zoom*mapView.fit;const threshold=Math.max(8,10/s);for(let i=0;i<lastTaskPath.length;i++){const p=lastTaskPath[i];if(Math.hypot(p[0]-col,p[1]-row)<=threshold)return i;}return -1;}
async function moveTaskPointFromMap(index,col,row){if(!lastMapData)return;const r=await(await fetch('/api/flight_task/move_point',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index,col,row,w:lastMapData.w,h:lastMapData.h})})).json();if(!r.ok){$('taskstatus').textContent=r.error||'move failed';return;}const st=r.task||{};setTaskConfig({points:st.points||[]});$('taskstatus').textContent=taskStatusText(st);}
async function deleteTaskPointFromMap(index){const r=await(await fetch('/api/flight_task/delete_point',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index})})).json();if(!r.ok){$('taskstatus').textContent=r.error||'delete failed';return;}const st=r.task||{};setTaskConfig({points:st.points||[]});selectedTaskPoint=-1;$('taskstatus').textContent=taskStatusText(st);taskEditModeUI();}
mapCanvas.addEventListener('wheel',e=>{e.preventDefault();if(!lastMapData)return;const r=mapCanvas.getBoundingClientRect();setMapZoom(mapView.zoom*Math.exp(-e.deltaY*0.0015),e.clientX-r.left,e.clientY-r.top,mapCanvas,lastMapData);},{passive:false});
mapCanvas.addEventListener('mousedown',async e=>{if(!lastMapData)return;const r=mapCanvas.getBoundingClientRect();const mx=e.clientX-r.left,my=e.clientY-r.top;if(setStartMode){e.preventDefault();e.stopPropagation();await setStartFromMapEvent(e);return;}if(addTaskMode){e.preventDefault();e.stopPropagation();const [col,row]=mapOverviewFromCanvas(mapCanvas,lastMapData,mx,my);await addTaskPointFromMap(col,row);return;}if(taskEditMode&&$('mode').value==='task'){const [col,row]=mapOverviewFromCanvas(mapCanvas,lastMapData,mx,my);const hit=taskPointHit(col,row);if(hit>=0){e.preventDefault();e.stopPropagation();selectedTaskPoint=hit;taskDrag={index:hit,col,row,moved:false};taskEditModeUI();return;}}mapView.drag={x:e.clientX,y:e.clientY,cx:mapView.cx,cy:mapView.cy};});
window.addEventListener('mousemove',e=>{if(!lastMapData)return;if(taskDrag){const r=mapCanvas.getBoundingClientRect();const [col,row]=mapOverviewFromCanvas(mapCanvas,lastMapData,e.clientX-r.left,e.clientY-r.top);const old=lastTaskPath[taskDrag.index]||[col,row];if(Math.hypot(col-old[0],row-old[1])>Math.max(8,10/(mapView.zoom*mapView.fit)))taskDrag.moved=true;taskDrag.col=col;taskDrag.row=row;return;}if(!mapView.drag)return;mapView.cx=mapView.drag.cx-(e.clientX-mapView.drag.x)/mapView.zoom;mapView.cy=mapView.drag.cy-(e.clientY-mapView.drag.y)/mapView.zoom;clampMapView(lastMapData);});
window.addEventListener('mouseup',async()=>{if(taskDrag){const drag=taskDrag;taskDrag=null;if(drag.moved)await moveTaskPointFromMap(drag.index,drag.col,drag.row);return;}mapView.drag=null;});
mapCanvas.addEventListener('contextmenu',async e=>{if(!taskEditMode||$('mode').value!=='task'||!lastMapData)return;e.preventDefault();const r=mapCanvas.getBoundingClientRect();const [col,row]=mapOverviewFromCanvas(mapCanvas,lastMapData,e.clientX-r.left,e.clientY-r.top);const hit=taskPointHit(col,row);if(hit>=0)await deleteTaskPointFromMap(hit);});
$('mapzoomin').onclick=()=>{if(lastMapData)setMapZoom(mapView.zoom*1.25,mapCanvas.width/2,mapCanvas.height/2,mapCanvas,lastMapData);};
$('mapzoomout').onclick=()=>{if(lastMapData)setMapZoom(mapView.zoom/1.25,mapCanvas.width/2,mapCanvas.height/2,mapCanvas,lastMapData);};
$('mapreset').onclick=()=>{if(lastMapData){mapView.cx=lastMapData.w/2;mapView.cy=lastMapData.h/2;mapView.zoom=1;}};
setInterval(pollState,500);setInterval(pollMapGuarded,100);setInterval(pollSensorsGuarded,100);
pollState();pollMap();startCam();
</script></body></html>"""


class WebUI:
    """Background simulation loop feeding the web interface endpoints."""

    def __init__(self, sim: Simulation, frame_every: int = 1, adaptive: bool = False):
        self.sim = sim
        self.frame_every = max(1, int(frame_every))
        self.adaptive = bool(adaptive)
        self._frame_ema: float | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.map_png: bytes | None = None  # overview PNG encoded once, served as-is
        self.map_shape: tuple[int, int] | None = None
        self.sensor_history: list[dict] = []
        self.frame_rgb: np.ndarray | None = None
        self.frame_jpg: bytes | None = None
        self.frame_seq = 0
        self._encoded_seq = -1
        self.lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.yaw_rate_deg = 0.0
        self.yaw_base_deg = 0.0

    def _loop(self) -> None:
        i = 0
        while self.running:
            try:
                sample_frame = i % self.frame_every == 0
                t0 = time.perf_counter()
                with self.lock:
                    if self.sim.control_mode.mode == "manual" and self.yaw_rate_deg:
                        yaw_deg = self.yaw_base_deg + self.yaw_rate_deg * self.sim.clock.sim_time
                        self.sim.manual_command["target_orientation"] = (math.radians(yaw_deg), 0.0, 0.0)
                    out = self.sim.step(sample_frame=sample_frame)
                if self.adaptive:
                    step_time = time.perf_counter() - t0
                    dt = self.sim.clock.base_dt
                    self._frame_ema = step_time if self._frame_ema is None else 0.8 * self._frame_ema + 0.2 * step_time
                    if self._frame_ema > dt * 1.15:
                        self.frame_every = max(self.frame_every, min(8, int(math.ceil(self._frame_ema / dt))))
                    elif self._frame_ema < dt * 1.15 and self.frame_every > 1:
                        self.frame_every -= 1
            except Exception:  # keep the loop alive on transient read errors
                i += 1
                continue
            i += 1
            if out.get("flight_task_complete"):
                self.running = False
                break
            if self.sim.control_mode.mode == "manual":
                x, y = out["gt"][0], out["gt"][1]
                minx, miny, maxx, maxy = self.sim.input.extent_m
                if not (minx <= x <= maxx and miny <= y <= maxy):
                    self.reset()  # left the map canvas in manual mode -> reset
                    continue
            if out["frame"] is not None:
                with self.frame_lock:
                    self.frame_rgb = out["frame"]
                    self.frame_seq += 1
            gt = out["gt"]
            lon, lat = self.sim.input.to_deg(float(gt[0]), float(gt[1]))
            rec = {
                "t": out["sim_time"],
                "lat": float(lat),
                "lon": float(lon),
                "alt": float(gt[2]),
                "baro": float(out["sensors"].get("baro", gt[2])),
                "starting_point": out.get("starting_point"),
            }
            est = out.get("est_latlon")
            if est is None and self.sim.nav is not None and hasattr(self.sim.nav, "latest"):
                est = self.sim.nav.latest()
            if est is not None:
                rec["nav_lat"] = float(est[0])
                rec["nav_lon"] = float(est[1])
            nav_obj = self.sim.nav
            nav_inner = getattr(nav_obj, "inner", nav_obj)
            if nav_inner is not None and hasattr(nav_inner, "last_conf") and getattr(nav_inner, "last_conf") is not None:
                rec["nav_conf"] = float(getattr(nav_inner, "last_conf"))
            self.sensor_history.append(rec)
            if len(self.sensor_history) > 10000:
                del self.sensor_history[: len(self.sensor_history) - 10000]

    def start(self) -> None:
        self.running = True
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def pause(self) -> None:
        self.running = False

    def reset(self) -> None:
        with self.lock:
            self.sim.reset()
        with self.frame_lock:
            self.frame_rgb = None
            self.frame_jpg = None
            self.frame_seq = 0
            self._encoded_seq = -1
        self.sensor_history = []

    def ensure_map(self) -> None:
        if self.map_png is None:
            overview = self.sim.input.overview(800)
            self.map_png = cv2.imencode(".png", cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))[1].tobytes()
            self.map_shape = overview.shape[:2]

    def latest_jpg(self) -> tuple[bytes | None, int]:
        with self.frame_lock:
            rgb = self.frame_rgb
            seq = self.frame_seq
        if rgb is None:
            return None, seq
        if seq != self._encoded_seq:
            jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
            with self.frame_lock:
                if seq == self.frame_seq:
                    self.frame_jpg = jpg
                    self._encoded_seq = seq
            return jpg, seq
        with self.frame_lock:
            return self.frame_jpg, seq


def create_app(sim: Simulation | None = None, frame_every: int = 1, adaptive: bool = False):
    """Flask app hosting the web interface nodes."""
    app = Flask(__name__)
    sim = sim or Simulation(mode="simulated", speed=5.0)
    ui = WebUI(sim, frame_every=frame_every, adaptive=adaptive)

    @app.route("/")
    def page():
        return PAGE

    @app.route("/api/control", methods=["POST"])
    def control_panel():
        data = request.get_json(force=True)
        if "mode" in data:
            sim.control_mode.mode = data["mode"]
        if "speed" in data:
            sim.clock.set_speed(float(data["speed"]))
        if "target_speed" in data or "target_height" in data or "target_yaw_deg" in data:
            cur = sim.manual_command
            # target yaw is an angle: wrap to [-180,180) server-side so it
            # circles back instead of accumulating (a client may send any value)
            yaw_deg = ((float(data.get("target_yaw_deg", np.degrees(cur["target_orientation"][0]))) + 180.0) % 360.0) - 180.0
            yaw = np.radians(yaw_deg)
            sim.manual_command = {
                "target_speed": float(data.get("target_speed", cur["target_speed"])),
                "target_height": float(data.get("target_height", cur["target_height"])),
                "target_orientation": (yaw, 0.0, 0.0),
            }
        if "yaw_rate_deg" in data:
            ui.yaw_rate_deg = float(data["yaw_rate_deg"])
            ui.yaw_base_deg = math.degrees(sim.manual_command["target_orientation"][0])
        if data.get("reset"):
            ui.reset()
        if "start" in data:
            ui.running = bool(data["start"])
            if ui.running:
                ui.start()
        return jsonify({"ok": True, "mode": sim.control_mode.mode, "speed": sim.clock.speed})

    @app.route("/api/start_position", methods=["POST"])
    def set_start_position():
        data = request.get_json(force=True)
        ui.ensure_map()
        out_shape = ui.map_shape
        minx, miny, maxx, maxy = sim.input.extent_m
        if "lat" in data and "lon" in data:
            x, y = sim.input.to_meters(float(data["lon"]), float(data["lat"]))
        elif "x_m" in data and "y_m" in data:
            x = float(data["x_m"])
            y = float(data["y_m"])
        else:
            col = float(data["col"])
            row = float(data["row"])
            w = float(data.get("w") or out_shape[1])
            h = float(data.get("h") or out_shape[0])
            x = minx + col / max(1.0, w) * (maxx - minx)
            y = maxy - row / max(1.0, h) * (maxy - miny)
        alt = float(data.get("altitude", sim.motion.start_position[2]))
        sim.motion.start_position = np.array([x, y, alt], dtype=np.float64)
        ui.reset()
        lon, lat = sim.input.to_deg(x, y)
        return jsonify({"ok": True, "lat": float(lat), "lon": float(lon), "alt": float(alt)})

    @app.route("/api/state")
    def state():
        gt = sim.latest.get("gt", np.zeros(6))
        target_yaw = float(sim.latest.get("yaw_target", 0.0))
        return jsonify(
            {
                "running": ui.running,
                "mode": sim.control_mode.mode,
                "speed": sim.clock.speed,
                "sim_time": sim.clock.sim_time,
                "gt": [float(v) for v in gt],
                "starting_point": sim.latest.get("starting_point"),
                "nav": sim.nav_name,
                "target_yaw": target_yaw,
                "target_speed": float(sim.latest.get("target_speed", sim.manual_command.get("target_speed", 0.0))),
                "target_height": float(sim.latest.get("target_height", sim.manual_command.get("target_height", 0.0))),
                "control_source": sim.control_source,
                "gt_output_enabled": sim.gt_output_enabled,
                "gt_auto_disable_after": sim.gt_auto_disable_after,
                "frame_every": ui.frame_every,
                "frame_ema": ui._frame_ema,
                "flight_task": sim.flight_task_status(),
                "flight_task_reset": bool(sim.latest.get("flight_task_reset", False)),
                "flight_task_complete": bool(sim.latest.get("flight_task_complete", False)),
                "wind": (
                    {"speed": round(w["speed"], 1), "dir_deg": round(math.degrees(w["dir"]), 1)}
                    if (w := sim.latest.get("wind")) is not None else None
                ),
            }
        )

    @app.route("/api/camera", methods=["GET", "POST"])
    def camera_parameters():
        p = sim.camera
        if request.method == "POST":
            data = request.get_json(force=True)
            if "shutter" in data:
                p.shutter = "rolling" if data["shutter"] == "rolling" else "global"
            if "f" in data:
                p.focal_length_mm = max(1.0, float(data["f"]))
            if "f35" in data:
                p.focal_length_35mm_equiv = max(1.0, float(data["f35"]))
                if "fov_x_deg" not in data:
                    p.fov_x = 2.0 * math.atan(18.0 / p.focal_length_35mm_equiv)
            if "fov_x_deg" in data:
                p.fov_x = math.radians(float(data["fov_x_deg"]))
            if "fov_y_deg" in data:
                p.fov_y = math.radians(float(data["fov_y_deg"]))
            if "rolling_severity" in data:
                p.rolling_severity = max(0.0, float(data["rolling_severity"]))
            if "motion_blur" in data:
                p.motion_blur = max(0.0, float(data["motion_blur"]))
            if "noise" in data:
                p.noise = max(0.0, float(data["noise"]))
            if "camera_fps" in data:
                fps = max(1.0, float(data["camera_fps"]))
                sim.camera_fps = fps
                sim.clock.base_dt = 1.0 / fps
                sim.nav_config["camera_fps"] = fps
                inner = getattr(sim.nav, "inner", sim.nav)
                if inner is not None and hasattr(inner, "set_camera_fps"):
                    inner.set_camera_fps(fps)
            # frame aspect follows the fov ratio so ground pixels stay isotropic:
            # the view changes aspect instead of squishing/stretching the scene
            p.height = max(
                60,
                min(1400, int(round(p.width * math.tan(p.fov_y / 2.0) / math.tan(p.fov_x / 2.0)))),
            )
        return jsonify(
            {
                "shutter": p.shutter,
                "fov_x_deg": round(math.degrees(p.fov_x), 1),
                "fov_y_deg": round(math.degrees(p.fov_y), 1),
                "rolling_severity": p.rolling_severity,
                "motion_blur": p.motion_blur,
                "noise": p.noise,
                "camera_fps": sim.camera_fps,
                "sensor": p.sensor,
                "sensor_width_mm": p.sensor_width_mm,
                "sensor_height_mm": p.sensor_height_mm,
                "pixel_size_um": p.pixel_size_um,
                "f": p.focal_length_mm,
                "f35": p.focal_length_35mm_equiv,
            }
        )

    @app.route("/api/wind", methods=["GET", "POST"])
    def wind_control():
        if request.method == "POST":
            sim.wind_enabled = bool(request.get_json(force=True).get("on", True))
        return jsonify({"on": sim.wind_enabled})

    @app.route("/api/flight", methods=["GET", "POST"])
    def flight_model_panel():
        me = sim.motion
        if request.method == "POST":
            data = request.get_json(force=True)
            if "max_roll_deg" in data:
                me.max_roll = math.radians(max(0.0, float(data["max_roll_deg"])))
            if "max_pitch_deg" in data:
                me.max_pitch = math.radians(max(0.0, float(data["max_pitch_deg"])))
            if "turn_tau" in data:
                me.turn_tau = max(0.05, float(data["turn_tau"]))
        return jsonify(
            {
                "max_roll_deg": round(math.degrees(me.max_roll), 1),
                "max_pitch_deg": round(math.degrees(me.max_pitch), 1),
                "turn_tau": me.turn_tau,
            }
        )

    @app.route("/api/flight_task", methods=["GET", "POST"])
    def flight_task_control():
        if request.method == "POST":
            data = request.get_json(force=True)
            if data.get("clear"):
                sim.set_flight_task(None)
            else:
                if sim.flight_task is None:
                    sim.set_flight_task(data)
                else:
                    task = sim.flight_task
                    if "points" in data:
                        sim.set_flight_task({**data, "points": data.get("points") or []})
                    else:
                        if "speed" in data:
                            task.speed = float(data["speed"])
                        if "lookahead_min" in data:
                            task.lookahead_min = float(data["lookahead_min"])
                        if "lookahead_gain" in data:
                            task.lookahead_gain = float(data["lookahead_gain"])
                        if "max_cross_angle_deg" in data:
                            task.max_cross_angle_deg = float(data["max_cross_angle_deg"])
                        if "cross_deadband_m" in data:
                            task.cross_deadband_m = float(data["cross_deadband_m"])
                        if "yaw_rate_limit_deg" in data:
                            task.yaw_rate_limit_deg = float(data["yaw_rate_limit_deg"])
                        if "arrival_radius_m" in data:
                            task.arrival_radius_m = float(data["arrival_radius_m"])
                        if "approach_radius_m" in data:
                            task.approach_radius_m = float(data["approach_radius_m"])
                        if "min_speed_factor" in data:
                            task.min_speed_factor = float(data["min_speed_factor"])
                        if any(k in data for k in ("loop_turns", "loop_radius_m", "turn_radius_m", "max_bank_deg", "max_angular_speed", "loop_min_turn_deg", "loop_align_deg", "loop_timeout_s")):
                            task.set_loop_params(
                                loop_turns=data.get("loop_turns"),
                                loop_radius_m=data.get("loop_radius_m"),
                                turn_radius_m=data.get("turn_radius_m"),
                                max_bank_deg=data.get("max_bank_deg"),
                                max_angular_speed=data.get("max_angular_speed"),
                                loop_min_turn_deg=data.get("loop_min_turn_deg"),
                                loop_align_deg=data.get("loop_align_deg"),
                                loop_timeout_s=data.get("loop_timeout_s"),
                            )
                    if data.get("mode") == "task":
                        sim.control_mode.mode = "task"
                        sim.control_source = "task"
        status = sim.flight_task_status()
        return jsonify({"task": status, "mode": sim.control_mode.mode})

    def _task_point_xy_from_request(data: dict) -> tuple[float, float]:
        ui.ensure_map()
        out_shape = ui.map_shape
        if "col" in data and "row" in data:
            minx, miny, maxx, maxy = sim.input.extent_m
            col = float(data["col"])
            row = float(data["row"])
            w = float(data.get("w") or out_shape[1])
            h = float(data.get("h") or out_shape[0])
            return (
                minx + col / max(1.0, w) * (maxx - minx),
                maxy - row / max(1.0, h) * (maxy - miny),
            )
        if data.get("lat") is not None and data.get("lon") is not None:
            return sim.input.to_meters(float(data["lon"]), float(data["lat"]))
        return (
            float(data.get("x_m", data.get("x", 0.0))),
            float(data.get("y_m", data.get("y", 0.0))),
        )

    @app.route("/api/flight_task/add_point", methods=["POST"])
    def flight_task_add_point():
        data = request.get_json(force=True)
        x, y = _task_point_xy_from_request(data)
        alt = float(data.get("altitude_m", data.get("altitude", sim.flight_altitude)))
        sim.add_flight_task_point(x, y, alt)
        if sim.control_mode.mode != "task":
            sim.control_mode.mode = "task"
            sim.control_source = "task"
        return jsonify({"ok": True, "task": sim.flight_task_status()})

    @app.route("/api/flight_task/move_point", methods=["POST"])
    def flight_task_move_point():
        data = request.get_json(force=True)
        try:
            index = int(data["index"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"ok": False, "error": "index is required"}), 400
        x, y = _task_point_xy_from_request(data)
        alt = data.get("altitude_m", data.get("altitude"))
        if not sim.move_flight_task_point(index, x, y, None if alt is None else float(alt)):
            return jsonify({"ok": False, "error": "invalid point index"}), 400
        return jsonify({"ok": True, "task": sim.flight_task_status()})

    @app.route("/api/flight_task/delete_point", methods=["POST"])
    def flight_task_delete_point():
        data = request.get_json(force=True)
        try:
            index = int(data["index"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"ok": False, "error": "index is required"}), 400
        if not sim.delete_flight_task_point(index):
            return jsonify({"ok": False, "error": "invalid point index"}), 400
        return jsonify({"ok": True, "task": sim.flight_task_status()})

    @app.route("/api/flight_task/save", methods=["POST"])
    def flight_task_save():
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            return jsonify({"ok": False, "error": "task must be a JSON object"}), 400
        payload = dict(data)
        payload.setdefault("mode", sim.control_mode.mode)
        NAV_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        FLIGHT_TASK_PATH.write_text(json.dumps(payload, indent=2))
        in_bounds = sim.flight_task_in_bounds(payload)
        return jsonify({"ok": True, "path": str(FLIGHT_TASK_PATH), "in_bounds": in_bounds})

    @app.route("/api/flight_task/saved")
    def flight_task_saved():
        if not FLIGHT_TASK_PATH.exists():
            return jsonify({"ok": False, "path": str(FLIGHT_TASK_PATH), "task": None})
        try:
            data = json.loads(FLIGHT_TASK_PATH.read_text())
        except Exception as e:
            return jsonify({"ok": False, "path": str(FLIGHT_TASK_PATH), "error": str(e), "task": None})
        return jsonify({"ok": True, "path": str(FLIGHT_TASK_PATH), "task": data, "in_bounds": sim.flight_task_in_bounds(data)})

    @app.route("/api/nav", methods=["GET", "POST"])
    def navigation_control():
        if request.method == "POST":
            data = request.get_json(force=True)
            name = data.get("nav") or None
            config = data.get("config") or {}
            if name and not config:
                path = _nav_config_path(name)
                if path.exists():
                    try:
                        config = json.loads(path.read_text())
                    except Exception:
                        config = {}
            with ui.lock:
                sim.set_nav(name, config)
            _save_current_nav(name, config)
        return jsonify(
            {
                "available": available_navigation_systems(),
                "current": sim.nav_name,
                "config": public_nav_config(sim.nav_config),
            }
        )

    @app.route("/api/nav/status")
    def navigation_status():
        nav = sim.nav
        inner = getattr(nav, "inner", nav)
        counters = {}
        for key in (
            "frames_offered",
            "frames_queued",
            "frames_sent",
            "frames_results",
            "frames_processed",
            "frames_skipped_camera",
            "frames_skipped_busy",
            "frames_skipped_rate",
            "last_conf",
            "last_status",
            "last_error",
            "camera_fps",
        ):
            if hasattr(inner, key):
                counters[key] = getattr(inner, key)
        if hasattr(nav, "error"):
            counters["async_error"] = nav.error()
        return jsonify({"nav": sim.nav_name, "counters": counters})

    @app.route("/api/nav/schema")
    def navigation_schema():
        name = request.args.get("nav") or ""
        path = _nav_config_path(name) if name else None
        saved = {}
        if path and path.exists():
            try:
                saved = json.loads(path.read_text())
            except Exception:
                saved = {}
        config = public_nav_config(saved or (sim.nav_config if name == sim.nav_name else {}))
        return jsonify({"nav": name, "schema": nav_config_schema(name, config), "config": config})

    @app.route("/api/nav/save", methods=["POST"])
    def navigation_save():
        data = request.get_json(force=True)
        name = str(data.get("nav") or "")
        config = data.get("config") or {}
        if not name:
            return jsonify({"error": "nav is required"}), 400
        NAV_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        path = _nav_config_path(name)
        path.write_text(json.dumps(config, indent=2))
        return jsonify({"path": str(path), "nav": name})

    @app.route("/api/nav/saved")
    def navigation_saved():
        name = request.args.get("nav") or ""
        if not name:
            return jsonify({"error": "nav is required"}), 400
        path = _nav_config_path(name)
        if not path.exists():
            return jsonify({"nav": name, "config": None})
        try:
            return jsonify({"nav": name, "path": str(path), "config": public_nav_config(json.loads(path.read_text()))})
        except Exception as e:
            return jsonify({"nav": name, "path": str(path), "error": str(e)}), 500

    @app.route("/api/input")
    def input_info():
        return jsonify(
            {
                "mode": "geotiff",
                "geotiff": sim.geotiff,
                "gsd": sim.input.gsd,
            }
        )

    @app.route("/api/map/image")
    def map_visualizer_image():
        ui.ensure_map()
        return Response(ui.map_png, mimetype="image/png")

    @app.route("/api/map")
    def map_visualizer():
        ui.ensure_map()
        out_shape = ui.map_shape
        trail = []
        for x, y in sim.trail[-1000:]:
            col, row = sim.input.meters_to_overview_px(x, y, out_shape)
            trail.append([col, row])
        est_trail = []
        for x, y in sim.est_trail[-1000:]:
            col, row = sim.input.meters_to_overview_px(x, y, out_shape)
            est_trail.append([col, row])
        task_path = []
        task_target = None
        task_status = sim.flight_task_status()
        if task_status:
            for x, y, _ in task_status.get("points_m") or task_status.get("effective_points_m", []):
                col, row = sim.input.meters_to_overview_px(float(x), float(y), out_shape)
                task_path.append([col, row])
            lx = task_status.get("lookahead_x")
            ly = task_status.get("lookahead_y")
            if lx is not None and ly is not None:
                col, row = sim.input.meters_to_overview_px(float(lx), float(ly), out_shape)
                task_target = [col, row]

        nav_overlays = []
        for item in sim.latest.get("nav_geometry") or []:
            coords = []
            for lat, lon in item.get("coords", []):
                x, y = sim.input.to_meters(float(lon), float(lat))
                col, row = sim.input.meters_to_overview_px(float(x), float(y), out_shape)
                coords.append([col, row])
            if not coords:
                continue
            nav_overlays.append(
                {
                    "type": item.get("type"),
                    "coords": coords,
                    "color": item.get("color", "#00ff88"),
                    "label": item.get("label", ""),
                    "style": item.get("style", {}),
                }
            )

        return jsonify(
            {
                "trail": trail,
                "est_trail": est_trail,
                "task_path": task_path,
                "task_target": task_target,
                "nav_overlays": nav_overlays,
                "w": out_shape[1],
                "h": out_shape[0],
                "nav": sim.nav_name,
            }
        )

    @app.route("/api/frame")
    def camera_view_visualization():
        jpg, _ = ui.latest_jpg()
        if jpg is None:
            return Response(status=204)
        return Response(jpg, mimetype="image/jpeg")

    @app.route("/api/stream")
    def camera_view_stream():
        """MJPEG stream: pushes the latest frame at 30 fps wall-clock cadence."""

        def gen():
            last_seq = -1
            next_t = time.monotonic()
            idle = 0.0
            while True:
                now = time.monotonic()
                if now < next_t:
                    time.sleep(next_t - now)
                next_t = max(next_t + 1.0 / 30.0, now)
                jpg, seq = ui.latest_jpg()
                if jpg is None or seq == last_seq:
                    idle += 1.0 / 30.0
                    if idle > 10.0:  # stream ended (page will reconnect on reload/start)
                        return
                    continue
                idle = 0.0
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/sensors/config", methods=["GET", "POST"])
    def sensor_error_config():
        s = sim.sensors
        if request.method == "POST":
            data = request.get_json(force=True)
            if "accel_noise" in data:
                s.accel_noise = max(0.0, float(data["accel_noise"]))
            if "gyro_noise" in data:
                s.gyro_noise = max(0.0, float(data["gyro_noise"]))
            if "baro_noise" in data:
                s.baro_noise = max(0.0, float(data["baro_noise"]))
            if "mag_noise" in data:
                s.mag_noise = max(0.0, float(data["mag_noise"]))
            if "mag_bias_deg" in data:
                s.mag_bias_rad = math.radians(float(data["mag_bias_deg"]))
            if "mag_declination_deg" in data:
                s.mag_declination_rad = math.radians(float(data["mag_declination_deg"]))
            if "mag_dip_deg" in data:
                s.mag_dip_rad = math.radians(float(data["mag_dip_deg"]))
            if "mag_offset_deg" in data:
                s.set_mag_offset_deg(float(data["mag_offset_deg"]))
            if "baro_bias_max_m" in data:
                s.baro_bias_max_m = max(0.0, float(data["baro_bias_max_m"]))
                s.reset()
            if "baro_bias_rw" in data:
                s.baro_bias_rw_m_sqrt_s = max(0.0, float(data["baro_bias_rw"]))
            if "gt_output_enabled" in data:
                sim.gt_output_enabled = bool(data["gt_output_enabled"])
            if "gt_auto_disable_after" in data:
                sim.gt_auto_disable_after = max(0.0, float(data["gt_auto_disable_after"]))
            if "baro_elevation_map" in data:
                path = data.get("baro_elevation_map") or None
                s.baro_elevation_map = path
                if path:
                    from ..core.elevation import ElevationSampler

                    sampler = ElevationSampler(path, sim.input.center)
                    s.baro_elevation_sampler = sampler.elevation_m
                    s.baro_elevation_start_m = sampler.elevation_m(0.0, 0.0)
                else:
                    s.baro_elevation_sampler = None
                s.reset()
        return jsonify(
            {
                "accel_noise": s.accel_noise,
                "gyro_noise": s.gyro_noise,
                "baro_noise": s.baro_noise,
                "mag_noise": s.mag_noise,
                "mag_bias_deg": round(math.degrees(s.mag_bias_rad), 3),
                "mag_declination_deg": round(math.degrees(s.mag_declination_rad), 3),
                "mag_dip_deg": round(math.degrees(s.mag_dip_rad), 3),
                "mag_offset_deg": round(s.mag_offset_deg, 3),
                "baro_bias_max_m": s.baro_bias_max_m,
                "baro_bias_rw": s.baro_bias_rw_m_sqrt_s,
                "baro_elevation_map": s.baro_elevation_map or "",
                "gt_output_enabled": sim.gt_output_enabled,
                "gt_auto_disable_after": sim.gt_auto_disable_after,
            }
        )

    @app.route("/api/sensors")
    def sensor_plotter():
        return jsonify(ui.sensor_history[-300:])

    return app, ui
