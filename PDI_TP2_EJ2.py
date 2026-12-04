import cv2
import numpy as np
import matplotlib.pyplot as plt

# Funcion auxiliar para mostrar imagenes
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


# Parametros generales
CARPETA = './Imagenes/'
IMAGENES = [f'img{i:02d}.png' for i in range(1, 13)]
CASO_EJEMPLO = 'img02.png'          # imagen cuyo proceso se muestra paso a paso
MOSTRAR_TODAS = False               # True: muestra el proceso de las 12 imagenes

K_TOPHAT = 15                       # elemento estructurante del top-hat
UMBRAL_TOPHAT = 70                  # umbral fijo sobre el top-hat
K_CLAUSURA = (21, 3)                # une los caracteres en un bloque
K_APERTURA = (1, 9)                 # corta las lineas finas horizontales
AREA_MIN, AREA_MAX = 400, 5000      # area de la patente
ALARG_MIN, ALARG_MAX = 1.4, 3.0     # ancho / alto
RECT_MIN = 0.5                      # area / area del rectangulo envolvente
TRANSICIONES_MIN = 5                # trazos claros en la fila central
MARGEN = 0.15                       # margen del recorte, como fraccion del alto del bloque

# B - Parametros de la segmentacion de caracteres
AMPLIACION = 3                      # factor de ampliacion del recorte
LARGO_LINEA_H = 0.2                 # largo del EE horizontal, como fraccion del ancho
LARGO_LINEA_V = 0.6                 # largo del EE vertical, como fraccion del alto
CAR_AREA_MIN = 15 * AMPLIACION**2   # descarta puntitos de ruido (~15 px originales)
CAR_ASPECTO_MIN, CAR_ASPECTO_MAX = 1.5, 3.0  # alto / ancho (info_patentes.txt)
CAR_TOL_ALTO = 0.25                 # todos los caracteres miden parecido: +-25% de la mediana


def contar_transiciones(binaria, x, y, w, h):
    """Cantidad de pasos de negro a blanco en las filas centrales del candidato."""
    filas = binaria[y + h // 4 : y + 3 * h // 4, x : x + w].astype(int)
    return float(np.median([(np.diff(fila) > 0).sum() for fila in filas]))


def detectar_patente(img_bgr):
    """Aplica las etapas A.1 a A.6 sobre una imagen y devuelve los resultados intermedios."""
    etapas = {'patente': None, 'recorte': None}

    # Etapa A.1: Escala de grises (la patente se distingue por brillo, no por color)
    etapas['original'] = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    etapas['gray'] = gray

    # Etapa A.2: Top-hat (original - apertura)
    # La apertura elimina los caracteres y deja el fondo; al restarla quedan solo los detalles
    # claros y finos, independientemente de la iluminacion. El elemento de 15x15 es mayor que
    # el ancho de un caracter (~8 px) y menor que las zonas claras grandes (capo, vereda).
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (K_TOPHAT, K_TOPHAT))
    etapas['apertura'] = cv2.morphologyEx(gray, cv2.MORPH_OPEN, se)
    etapas['tophat'] = cv2.subtract(gray, etapas['apertura'])

    # Etapa A.3: Umbralado
    # Umbral fijo: el histograma del top-hat no es bimodal y Otsu corta muy bajo (~30).
    _, binaria = cv2.threshold(etapas['tophat'], UMBRAL_TOPHAT, 255, cv2.THRESH_BINARY)
    etapas['binaria'] = binaria

    # Etapa A.4: La clausura une los caracteres en un bloque (21 px es mas que el espacio entre
    # grupos de caracteres, ~12-15 px); la apertura corta las lineas finas horizontales que
    # quedaron pegadas (9 px es mas alto que las lineas del paragolpes/rejilla, 2-5 px, y
    # mas bajo que la patente).
    se_cl = cv2.getStructuringElement(cv2.MORPH_RECT, K_CLAUSURA)
    se_ap = cv2.getStructuringElement(cv2.MORPH_RECT, K_APERTURA)
    etapas['clausura'] = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, se_cl)
    etapas['bloques'] = cv2.morphologyEx(etapas['clausura'], cv2.MORPH_OPEN, se_ap)

    # Etapa A.5: Componentes conectadas y filtrado por area, alargamiento y rectangularidad
    n, _, stats, _ = cv2.connectedComponentsWithStats(etapas['bloques'], connectivity=8)
    candidatos = []
    for k in range(1, n):
        x, y, w, h, area = map(int, stats[k])
        alarg, rect = w / h, area / (w * h)
        if AREA_MIN < area < AREA_MAX and ALARG_MIN < alarg < ALARG_MAX and rect > RECT_MIN:
            trans = contar_transiciones(binaria, x, y, w, h)
            candidatos.append(dict(x=x, y=y, w=w, h=h, rect=rect, trans=trans))
    etapas['candidatos'] = candidatos

    # Etapa A.6: Entre los candidatos con caracteres se elige el mas rectangular
    # Una patente tiene 6 caracteres, asi que la fila central cruza al menos 5 trazos claros.
    con_caracteres = [c for c in candidatos if c['trans'] >= TRANSICIONES_MIN]
    if con_caracteres:
        p = max(con_caracteres, key=lambda c: c['rect'])
        # El bloque abarca solo los caracteres: se agrega un margen proporcional a su alto para
        # incluir la placa completa, igual si la patente esta cerca o lejos de la camara.
        m = round(MARGEN * p['h'])
        x0, y0 = max(p['x'] - m, 0), max(p['y'] - m, 0)
        etapas['patente'] = p
        etapas['recorte'] = etapas['original'][y0:p['y'] + p['h'] + m, x0:p['x'] + p['w'] + m]
        etapas['recorte_gris'] = gray[y0:p['y'] + p['h'] + m, x0:p['x'] + p['w'] + m]
        etapas['recorte_bloques'] = etapas['bloques'][y0:p['y'] + p['h'] + m, x0:p['x'] + p['w'] + m]
    return etapas


def segmentar_caracteres(etapas):
    """Aplica las etapas B.1 a B.5 sobre la patente detectada en el punto A."""
    etapas['caracteres'], etapas['grupos_ok'] = [], False
    if etapas['patente'] is None:
        return etapas

    # Etapa B.1: Ampliacion del recorte
    # Los caracteres miden ~6 px de ancho y los separa ~1 px: al umbralar se pegan entre si.
    # Ampliando con interpolacion, ese espacio pasa a ser una transicion de varios pixeles.
    def ampliar(img, interp):
        return cv2.resize(img, None, fx=AMPLIACION, fy=AMPLIACION, interpolation=interp)
    etapas['ampliada'] = ampliar(etapas['recorte_gris'], cv2.INTER_CUBIC)
    zona = ampliar(etapas['recorte_bloques'], cv2.INTER_NEAREST) > 0

    # Etapa B.2: Umbral de Otsu calculado solo sobre la zona de caracteres (bloque de A.4)
    # Ahi solo hay dos clases, fondo negro de la placa y caracteres blancos: histograma bimodal,
    # el caso para el que Otsu esta pensado. Si se calcula sobre todo el recorte, el auto y la
    # vereda agregan otras clases y el umbral queda mal. No se usa top-hat: con el desenfoque, el
    # centro de la M es una zona clara ancha que el top-hat le resta y la parte en pedazos.
    umbral, _ = cv2.threshold(etapas['ampliada'][zona], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    etapas['binaria_b'] = np.where(etapas['ampliada'] > umbral, 255, 0).astype(np.uint8)

    # Etapa B.3: Quitar las lineas del marco
    # Una apertura con un EE largo conserva solo lo que es al menos tan largo como el EE: las
    # lineas del marco. Los caracteres son mas cortos y no quedan. Se restan de la binaria.
    alto, ancho = etapas['binaria_b'].shape
    se_h = cv2.getStructuringElement(cv2.MORPH_RECT, (int(LARGO_LINEA_H * ancho), 1))
    se_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(LARGO_LINEA_V * alto)))
    etapas['lineas'] = cv2.bitwise_or(cv2.morphologyEx(etapas['binaria_b'], cv2.MORPH_OPEN, se_h),
                                      cv2.morphologyEx(etapas['binaria_b'], cv2.MORPH_OPEN, se_v))
    etapas['sin_lineas'] = cv2.subtract(etapas['binaria_b'], etapas['lineas'])

    # Etapa B.4: Componentes conectadas y filtrado por area, relacion alto/ancho y altura
    # La altura parecida a la mediana descarta restos del marco y del texto "ARGENTINA".
    n, _, stats, _ = cv2.connectedComponentsWithStats(etapas['sin_lineas'], connectivity=8)
    cand = [tuple(map(int, stats[k][:4])) for k in range(1, n) if stats[k][4] >= CAR_AREA_MIN
            and CAR_ASPECTO_MIN <= stats[k][3] / stats[k][2] <= CAR_ASPECTO_MAX]
    if cand:
        alto_med = np.median([c[3] for c in cand])
        cand = [c for c in cand if abs(c[3] - alto_med) <= CAR_TOL_ALTO * alto_med]

    # Etapa B.5: Orden y verificacion (info_patentes.txt: dos grupos de 3 caracteres)
    # Se ordenan de izquierda a derecha; el mayor espacio tiene que estar entre el 3ro y el 4to.
    etapas['caracteres'] = sorted(cand)
    c = etapas['caracteres']
    espacios = [c[j + 1][0] - (c[j][0] + c[j][2]) for j in range(len(c) - 1)]
    etapas['grupos_ok'] = len(c) == 6 and int(np.argmax(espacios)) == 2
    return etapas


# Funciones para mostrar resultados
def dibujar_candidatos(etapas):
    """Candidatos en amarillo, patente elegida en verde."""
    img = etapas['original'].copy()
    for c in etapas['candidatos']:
        es_patente = c is etapas['patente']
        cv2.rectangle(img, (c['x'], c['y']), (c['x'] + c['w'], c['y'] + c['h']),
                      (0, 255, 0) if es_patente else (255, 255, 0), 2 if es_patente else 1)
    return img


def mostrar_proceso(nombre, etapas):
    """Muestra todas las etapas en una sola figura; los paneles comparten el zoom."""
    pasos = [
        (etapas['original'],          True,  "A.1 - Imagen original"),
        (etapas['gray'],              False, "A.1 - Escala de grises"),
        (etapas['apertura'],          False, f"A.2 - Apertura {K_TOPHAT}x{K_TOPHAT}"),
        (etapas['tophat'],            False, "A.2 - Top-hat"),
        (etapas['binaria'],           False, f"A.3 - Umbral {UMBRAL_TOPHAT}"),
        (etapas['clausura'],          False, f"A.4 - Clausura {K_CLAUSURA[0]}x{K_CLAUSURA[1]}"),
        (etapas['bloques'],           False, f"A.4 - Apertura {K_APERTURA[0]}x{K_APERTURA[1]}"),
        (dibujar_candidatos(etapas),  True,  "A.5 - Candidatos y patente elegida"),
    ]
    plt.figure(figsize=(16, 10), layout='constrained')
    plt.suptitle(f"A - Deteccion de la patente: proceso sobre {nombre}", fontsize=14)
    ax1 = None
    for k, (img, color, titulo) in enumerate(pasos, start=1):
        ax = plt.subplot(3, 3, k, sharex=ax1, sharey=ax1)
        ax1 = ax1 or ax
        imshow(img, new_fig=False, title=titulo, color_img=color)
    plt.subplot(3, 3, 9)
    if etapas['recorte'] is not None:
        imshow(etapas['recorte'], new_fig=False, title="A.6 - Patente segmentada", color_img=True)
    else:
        plt.title("A.6 - No se detecto la patente"); plt.axis('off')
    plt.show(block=False)


def mostrar_proceso_B(nombre, etapas):
    """Muestra las etapas del punto B; los paneles comparten el zoom."""
    if etapas['patente'] is None:
        return
    caracteres = cv2.cvtColor(etapas['ampliada'], cv2.COLOR_GRAY2RGB)
    for (x, y, w, h) in etapas['caracteres']:
        cv2.rectangle(caracteres, (x, y), (x + w, y + h), (0, 255, 0), 2)
    pasos = [
        (etapas['ampliada'],   False, f"B.1 - Recorte ampliado x{AMPLIACION}"),
        (etapas['binaria_b'],  False, "B.2 - Umbral de Otsu (zona de caracteres)"),
        (etapas['lineas'],     False, "B.3 - Lineas del marco"),
        (etapas['sin_lineas'], False, "B.3 - Sin lineas del marco"),
        (caracteres,           True,  f"B.4/B.5 - Caracteres: {len(etapas['caracteres'])}"),
    ]
    plt.figure(figsize=(16, 7), layout='constrained')
    plt.suptitle(f"B - Segmentacion de caracteres: proceso sobre {nombre}", fontsize=14)
    ax1 = None
    for k, (img, color, titulo) in enumerate(pasos, start=1):
        ax = plt.subplot(2, 3, k, sharex=ax1, sharey=ax1)
        ax1 = ax1 or ax
        imshow(img, new_fig=False, title=titulo, color_img=color)
    plt.show(block=False)


# Programa principal
print("=" * 70)
print("A. DETECCION DE LA PATENTE")
print("=" * 70)

resultados = {}
for nombre in IMAGENES:
    img_bgr = cv2.imread(CARPETA + nombre)
    resultados[nombre] = detectar_patente(img_bgr)

detectadas = sum(r['patente'] is not None for r in resultados.values())
print(f"\nResumen: patente detectada en {detectadas} de {len(IMAGENES)} imagenes")

for nombre in (IMAGENES if MOSTRAR_TODAS else [CASO_EJEMPLO]):
    mostrar_proceso(nombre, resultados[nombre])

print("\n" + "=" * 70)
print("B. SEGMENTACION DE CARACTERES")
print("=" * 70)

for nombre in IMAGENES:
    segmentar_caracteres(resultados[nombre])
    r = resultados[nombre]
    print(f"{nombre}: {len(r['caracteres'])} caracteres, grupos 3+3: {'si' if r['grupos_ok'] else 'no'}")

correctas = sum(r['grupos_ok'] for r in resultados.values())
print(f"\nResumen: patente segmentada en 2 grupos de 3 en {correctas} de {len(IMAGENES)} imagenes")

for nombre in (IMAGENES if MOSTRAR_TODAS else [CASO_EJEMPLO]):
    mostrar_proceso_B(nombre, resultados[nombre])

plt.show()
