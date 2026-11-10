# 🧠 DOCUMENTATION.md · Fundamentos Técnicos de NEURO//SIM

Este documento detalla la arquitectura matemática, la tubería de parseo estructurado y el sistema de codificación cromática-funcional utilizado en **NEURO//SIM**.

---

## 1. Matemática de la Geometría y Visualización 3D

El cerebro en NEURO//SIM no es un conjunto aleatorio de esferas, sino un modelo anatómico simplificado referenciado en el espacio estereotáxico **MNI (Montreal Neurological Institute)**.

### 1.1. Sistema de Coordenadas MNI
Cada estructura cerebral se define inicialmente en coordenadas milimétricas $(x, y, z)$:
- **Eje $X$ (Mediolateral):** $x < 0$ Hemisferio Izquierdo, $x > 0$ Hemisferio Derecho, $x = 0$ Línea Media.
- **Eje $Y$ (Anteroposterior):** $y > 0$ Anterior (Rostral), $y < 0$ Posterior (Caudal).
- **Eje $Z$ (Dorsoventral):** $z > 0$ Superior (Dorsal), $z < 0$ Inferior (Ventral).

Para el renderizado en la escena 3D de Plotly, las coordenadas milimétricas se escalan por un factor de conversión:
$$\vec{P}_{\text{escena}} = \text{SCALE} \cdot \begin{pmatrix} x \\ y \\ z \end{pmatrix}, \quad \text{donde } \text{SCALE} = 0.1 \text{ cm/mm}$$

Las estructuras con lateralidad bilateral se duplican automáticamente como nodos especulares:
$$\vec{P}_L = \begin{pmatrix} -|x| \\ y \\ z \end{pmatrix} \cdot 0.1, \quad \vec{P}_R = \begin{pmatrix} +|x| \\ y \\ z \end{pmatrix} \cdot 0.1$$

---

### 1.2. Malla Holográfica de la Corteza (Mesh3d)
Para generar la silueta semitransparente de ambos hemisferios se utiliza una parametrización de elipsoides deformados con funciones armónicas que emulan los surcos y circunvoluciones cerebrales (*sulci* y *gyri*):

Dados los parámetros angulares $u \in [-\pi/2, \pi/2]$ y $v \in [0, \pi]$, y los semiejes corticales $(a, b, c) = (6.6, 8.6, 6.4)\text{ cm}$:

$$R(u, v) = 1.0 + 0.03 \cdot \sin(9u) \cdot \sin(11v)$$
$$\begin{aligned}
x(u, v) &= a \cdot \sin(v) \cos(u) \cdot R(u, v) + \Delta x_{\text{fisura}} \\
y(u, v) &= b \cdot \sin(v) \sin(u) \cdot R(u, v) \\
z(u, v) &= c \cdot \cos(v) \cdot R(u, v)
\end{aligned}$$

- **Aplanamiento ventral:** Para acomodar el tronco encefálico y el cerebelo, cuando $z < 0$, se comprime verticalmente: $z \leftarrow z \cdot 0.62$.
- **Fisura longitudinal:** Se aplica un desplazamiento lateral $\Delta x = \pm 0.15\text{ cm}$ para separar los dos hemisferios.
- El **cerebelo** se parametriza como un elipsoide caudal independiente con armónicos de alta frecuencia $R_c(v) = 1 + 0.04 \sin(14v)$, y el **tronco encefálico** como un cono cilíndrico truncado con radio decreciente.

---

### 1.3. Conexiones Sinápticas con Curvas de Bézier Cuadráticas
Las vías neuronales (tractos y fascículos) se grafican no como líneas rectas, sino como curvas tensadas en el espacio 3D para evitar cruzamientos artificiales a través del núcleo del cerebro.

Para conectar el nodo $\vec{P}_0$ con $\vec{P}_1$:
1. Se calcula el punto medio: $\vec{M} = \frac{\vec{P}_0 + \vec{P}_1}{2}$.
2. Se deriva un vector de curvatura radial hacia el exterior respecto al baricentro cerebral $\vec{C}_{\text{cerebro}} = (0, -1.7, 1.2)$:
   $$\vec{d} = \frac{\vec{M} - \vec{C}_{\text{cerebro}}}{\|\vec{M} - \vec{C}_{\text{cerebro}}\|}$$
3. Se calcula el punto de control elevado:
   $$\vec{P}_c = \vec{M} + \kappa \cdot \|\vec{P}_1 - \vec{P}_0\| \cdot \vec{d}, \quad \text{con } \kappa \approx 0.22$$
4. La curva paramétrica resultante para $t \in [0, 1]$ es:
   $$\vec{B}(t) = (1 - t)^2 \vec{P}_0 + 2(1 - t)t \vec{P}_c + t^2 \vec{P}_1$$

---

### 1.4. Dinámica de Partículas e Impulsos
Para representar los potenciales de acción viajando a lo largo de los axones, se calcula la posición discreta de partículas en fase $\phi \in [0, 1)$ a lo largo de la longitud de arco aproximada de cada curva Bézier:
$$t_i = \left(\phi + \frac{i}{K}\right) \pmod{1}, \quad \text{donde } K = 1 + \lfloor 3 \cdot \text{actividad} \rfloor$$

---

## 2. Parseo y Validación del JSON de Gemini

El razonamiento clínico producido por el modelo Gemini se procesa mediante una cadena que asegura robustez ante anomalías de formato:

```
LLM Raw Output
   │
   ▼
[Extracción de Bloque JSON (Regex / Fences ```json)]
   │
   ▼
[Saneamiento Sintáctico (Comas colgantes, comillas tipográficas “ ”)]
   │
   ▼
[Validación de Esquema con Pydantic v2]
   ├─ Coerción de porcentajes (0-1 a 0-100)
   ├─ Inferencia de lateralidad (Bilateral / L / R)
   ├─ Tolerancia a formatos de neurotransmisores (Lista u Objeto clave-valor)
   └─ Normalización de Severidad (Leve / Moderado / Severo)
   │
   ▼
[Post-procesamiento e Indización Anatómica]
   ├─ Resolución difusa de nombres de regiones y sinónimos (DLPFC -> corteza_prefrontal_dorsolateral)
   └─ Homologación cromática hacia la paleta HEX estándar
```

---

## 3. Diccionario de Colores Neurológicos

Cada región activa se visualiza con un color que refleja la naturaleza funcional y afectiva de su activación predominante:

| Categoría | Color HEX | Nombre | Significado Neurobiológico y Psicológico |
| :--- | :---: | :---: | :--- |
| **`estres`** | `#FF1744` | **Rojo** | Estrés, amenaza, miedo, alarma (eje HPA, amígdala, activación simpática). |
| **`recompensa`** | `#FFD600` | **Amarillo** | Recompensa, placer, motivación, anticipación (vía mesolímbica dopaminérgica). |
| **`calma`** | `#2979FF` | **Azul** | Lógica, calma, control cognitivo ejecutivo y regulación *top-down* (CPFdl). |
| **`emocion_intensa`**| `#FF00E5`| **Magenta** | Emociones intensas: duelo, amor, ira, apego, afecto desbordante. |
| **`memoria`** | `#00E676` | **Verde** | Memoria declarativa, aprendizaje, contextualización hipocampal. |
| **`dolor`** | `#FF9100` | **Naranja** | Dolor físico o social, malestar visceral e interocepción insular. |
| **`sensorial`** | `#00E5FF` | **Cian** | Procesamiento sensorial, alerta perceptiva motora y talámica. |
| **`inhibicion`** | `#7C4DFF` | **Violeta** | Inhibición conductual, apatía, agotamiento o hipoactividad funcional. |
| **`basal`** | `#3A5F7A` | **Gris azulado**| Región cerebral en estado de reposo / actividad basal de fondo. |

### Normalización de Color
Si el modelo responde con un nombre de color (ej. *"rojo"* o *"red"*), un valor RGB (`rgb(255, 23, 68)`), o una categoría funcional, la función `normalize_color()` y `resolve_category()` resuelven la entrada hacia el código hexadecimal de la paleta y determinan la distancia euclidiana en el espacio RGB para vincularlo a la leyenda interactiva.

---

## 4. Arquitectura del Módulo de Consulta Médica (MedGemma + Gemini)

El módulo `MED//CONSULTA` incorpora un flujo completo de tele-entrevista médica, razonamiento diagnóstico, auditoría cruzada y documentación formal:

```mermaid
flowchart TD
    A["👤 Paciente en Consulta"] -->|"Respuestas en lenguaje coloquial"| B["🩺 MedGemma (Entrevistador Clínico)"]
    B -->|"Anamnesis guiada por fases (ALICIA)"| B
    B -->|"Conclusión de anamnesis"| C["📋 MedGemma (Transcripción Técnica)"]
    C -->|"Semiología formal y CIE-10"| D["🔬 Pre-Diagnóstico e Hipótesis"]
    D --> E["🧪 Plan de Pruebas & Tratamiento"]
    D --> F["🛡️ Gemini API (Auditor Clínico)"]
    E --> F
    F -->|"Dictamen de Seguridad & Concordancia %"| G["📄 Generador ReportLab (PDF)"]
    D --> G
    C --> G
    G --> H["📥 Descarga de Informe Médico Estandarizado"]
    D -->|"Enlace Bidireccional"| I["🧠 Visualización en Simulador NeuroSim 3D"]
```

### 4.1. Fases del Protocolo de Anamnesis
1. **Motivo de Consulta:** Identificación del síntoma cardinal o molestia predominante.
2. **Semiología ALICIA:** Aparición, Localización, Intensidad (EVA 1-10), Carácter (pulsátil, opresivo, etc.), Irradiación y Factores Atenuantes/Agravantes.
3. **Antecedentes Mórbidos:** Enfermedades previas, cirugías, medicación habitual y alergias.
4. **Revisión por Sistemas y Alarmas (*Red Flags*):** Descarte de fiebre, rigidez meníngea, síncope, disnea súbita o déficit neurológico focal.
5. **Conclusión y Síntesis Técnica:** Estructuración del pre-diagnóstico y plan.

### 4.2. Validación Cruzada con Gemini API
El dictamen de Gemini audita:
- **Índice de Concordancia Técnica:** Coherencia de la sospecha clínica respecto a la semiología descrita.
- **Detección de Banderas Rojas:** Alertas críticas (ej. descarte de síndrome coronario agudo ante dolor torácico).
- **Adecuación Terapéutica:** Verificación de inocuidad de las medidas y pautas de alarma.

### 4.3. Motor de PDF Estandarizado (ReportLab Platypus)
Implementado mediante un canvas de dos pasadas (`NumberedCanvas`) que genera un documento clínico formal con:
- Encabezado institucional con ID/folio confidencial único.
- Ficha técnica y transcripción formal en lenguaje técnico médico.
- Tabla de diagnósticos diferenciales con nivel de sospecha y justificación.
- Protocolo de estudios paraclínicos ordenados por prioridad de urgencia.
- Medidas terapéuticas, datos de alarma para urgencias y sello de auditoría IA.
- Descargo médico-legal ético y regulatorio.
