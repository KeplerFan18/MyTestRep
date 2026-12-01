# TIFF Camera Simulator — Автономная визуальная навигация БПЛА (`visual_nav`)

Симулятор полёта дрона (БПЛА) с камерой и веб-интерфейсом на базе карты GeoTIFF. Навигационный модуль `visual_nav` работает **без GPS**: он оценивает положение и курс дрона по визуальной одометрии (оптическому потоку / кадрам камеры), сопоставлению с картой GeoTIFF и данным бортовых датчиков (высота/барометр, курс/магнитометр, угловые скорости/гироскоп), с учётом ветра.

В режиме полётного задания (`task`) дрон летит от точки старта (`HOME`) к заданным точкам маршрута, автоматически возвращается к `HOME` и ставит симуляцию на паузу после возвращения на базу.

## Структура проекта

В корне репозитория находятся:
- `simulator/` — ядро симулятора, обработка камеры и изображений (`imaging`), навигация (`navigation`, включая `visual_nav`), работа с данными (`data`) и веб-интерфейс (`web`).
- `nav_configs/` — конфигурации навигации.
- `google_fm_center_10km_0.29_aligned.tif` — файл GeoTIFF-карты в корневой папке проекта (если в вашей копии репозитория файл не скачан автоматически, положите `google_fm_center_10km_0.29_aligned.tif` в корень проекта рядом с `requirements.txt`).
- `requirements.txt` — список Python-библиотек для работы симулятора.
- `.venv/` — виртуальное окружение (у автора уже создано и активировано; если у вас его нет или оно не активировано — создайте и активируйте ниже).

## Требования и установка окружения

Рекомендуемая версия: **Python 3.12**.

Если виртуальное окружение `.venv` уже создано и активировано — этот шаг можно пропустить. Если нужно настроить с нуля:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(На Windows в PowerShell активация: `.\.venv\Scripts\Activate.ps1`)*

## Запуск симулятора

Убедитесь, что окружение `.venv` активировано, а файл `google_fm_center_10km_0.29_aligned.tif` лежит в корне проекта. Выполните команду в терминале из корня репозитория (она освободит порт `8913`, запустит симулятор с настроенным конфигом `visual_nav` и применит параметры полёта через API):

```bash
pkill -f "simulator.main.*8913" || true
sleep 1
python -m simulator.main --web --port 8913 --geotiff ./google_fm_center_10km_0.29_aligned.tif --nav visual_nav --mode task --task-once --nav-config '{"auto_return_home":true,"stop_on_home_arrival":true,"home_stop_radius_m":15.0,"home_departure_min_m":120.0,"show_ideal_point":true,"ideal_speed_mps":0,"draw_overlay":true,"draw_trail":true,"draw_route_to_next":true,"vo_pos_alpha":0.30,"wind_alpha":0.12,"min_match_inliers":10,"target_search_radius_m":450.0,"ref_snap_alpha":0.85,"kf_snap_alpha":0.60,"max_snap_jump_m":180.0,"keyframe_spacing_m":100.0,"keyframe_search_radius_m":250.0,"match_every_n_frames":5}' &
SIM_PID=$!
sleep 2
python - << 'EOF'
import json, urllib.request
payload = {
    "task_speed": 15.0,
    "lookahead_min": 30.0,
    "lookahead_gain": 1.5,
    "max_cross_angle_deg": 30.0,
    "yaw_rate_limit_deg": 35.0,
    "arrival_radius": 30.0,
    "approach_radius": 90.0
}
for endpoint in ("[http://127.0.0.1:8913/api/flight_task](http://127.0.0.1:8913/api/flight_task)", "[http://127.0.0.1:8913/api/task](http://127.0.0.1:8913/api/task)"):
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print("Applied via", endpoint, "status:", resp.status)
            break
    except Exception:
        continue
EOF
wait $SIM_PID
```

После запуска откройте в браузере адрес:

`http://127.0.0.1:8913`

## Что и как нажимать в интерфейсе

1. **Задать точку старта (`HOME`):** нажмите кнопку **Set starting point**, затем кликните левой кнопкой мыши по нужному месту на карте (**Map visualizer**).
2. **Добавить точку маршрута:** нажмите кнопку **Add task point**, затем кликните на карте точку, куда должен лететь дрон (при необходимости можно добавить несколько точек; для правки/удаления используются **Edit task points**, **Delete selected**, **Clear task**).
3. **Запустить полёт:** нажмите **Start** в панели управления (**Control panel**).
4. **Во время полёта:**
   - в **Map visualizer** отображаются карта, траектория, точки маршрута/`HOME`, реальное положение дрона (`GT`) и расчётная навигация (`nav`);
   - в **Camera view** виден текущий вид с камеры дрона;
   - в **Position plotter** отображаются графики координат/высоты и уверенности навигации (`conf`);
   - в панели **Flight task** можно при необходимости подстроить параметры полёта (скорость, упреждение, ограничение скорости рыскания, радиус прибытия и др.) и смотреть текущее состояние (`seg`, `cross`, `next`, `src`).
5. **Остановка и сброс:** при возвращении дрона в точку `HOME` после прохождения маршрута симуляция автоматически встаёт на паузу. Для ручной паузы/продолжения нажмите **Pause** / **Start**, для перезапуска сценария — **Reset**.