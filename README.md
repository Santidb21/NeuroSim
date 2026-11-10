# 🧠 NEURO//SIM · Simulador de Actividad Neuronal

Simulador interactivo de actividad neuronal y respuesta psicofisiológica que toma descripciones de estados emocionales o casos clínicos en lenguaje natural, razona sobre las regiones cerebrales y neurotransmisores implicados usando **LangChain** + **Gemini**, y visualiza el cerebro en un modelo holográfico 3D con estética **Cyberpunk/Sci-Fi** en **Plotly** y **Streamlit**.

---

## 🚀 Requisitos e Instalación

### 1. Prerrequisitos
- Python 3.10 o superior (compatible con Python 3.11, 3.12 y 3.14).
- Una clave de API de Google Gemini ([Google AI Studio](https://aistudio.google.com/)).

### 2. Clonar o acceder a la carpeta
```bash
cd ~/Desktop/Cerebro
```

### 3. Crear y activar entorno virtual
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Instalar dependencias
```bash
pip install -r requirements.txt
```

---

## 🔑 Configuración de `GEMINI_API_KEY`

Tienes **3 opciones** para configurar tu clave de API:

### Opción A: Archivo `.env` (Recomendada)
Copia la plantilla y coloca tu clave:
```bash
cp .env.example .env
```
Edita `.env`:
```env
GEMINI_API_KEY="AIzaSy..."
```

### Opción B: Streamlit Secrets
Copia la plantilla a la carpeta `.streamlit`:
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
Edita `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "AIzaSy..."
```

### Opción C: Variable de entorno del sistema o desde la UI
Puedes exportarla en tu terminal:
```bash
export GEMINI_API_KEY="AIzaSy..."
```
O introducirla directamente en el campo de contraseña en la barra lateral de la aplicación web.

---

## 🖥️ Ejecución de la Aplicación

Con el entorno virtual activado y la clave configurada:

```bash
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador web en `http://localhost:8501`.

> **Modo Demo (Sin API Key):** Si aún no tienes API Key, puedes presionar el botón **"🧪 Cargar casos demo (sin API)"** en la barra lateral para explorar la interfaz con simulaciones precalculadas.

---

## 🧬 Características del Sistema

1. **Grafo Cerebral 3D Interactivo:**
   - Coordenadas anatómicas MNI proyectadas a escala 3D.
   - Nodos con efecto *glow* y tamaño proporcional a la intensidad de activación.
   - Conexiones sinápticas curvas (Bézier cuadrático) con flujo animado de impulsos.
   - Carcasa cortical holográfica semitransparente con wireframe.

2. **Razonamiento Clínico con Gemini:**
   - Mapeo estricto a regiones anatómicas y vías neurofuncionales.
   - Estimación de niveles de neurotransmisores (Dopamina, Serotonina, Cortisol, etc.) respecto a la línea base fisiológica (50%).
   - Desglose de síntomas físicos categorizados por sistema biológico.
   - Hipótesis diagnóstica con severidad y valencia emocional.

3. **Consulta Médica & Entrevista Clínica (MedGemma + Gemini):**
   - **Entrevista Médica Interactiva:** Diálogo clínico guiado por fases semiológicas (Motivo de consulta, Semiología ALICIA, Antecedentes, Revisión por sistemas y Alarmas).
   - **Transcripción Técnica por MedGemma:** Conversión de las respuestas coloquiales del paciente a terminología médica técnica estandarizada.
   - **Pre-Diagnóstico y Diagnósticos Diferenciales:** Hipótesis diagnóstica con código CIE-10, diagnósticos diferenciales con probabilidad y justificación fisiopatológica.
   - **Pruebas y Tratamiento:** Protocolo de estudios paraclínicos recomendados (Laboratorio, Gabinete, Imagen) y plan terapéutico con signos de alarma.
   - **Validación Cruzada con Gemini API:** Auditoría médica de seguridad, cálculo de índice de concordancia (%) y detección de banderas rojas.
   - **Generación de PDF Estandarizado:** Exportación directa de un informe clínico formal con diseño editorial médico profesional generado con ReportLab.
   - **Enlace Bidireccional con NeuroSim 3D:** Envío del cuadro clínico directamente al simulador neuronal para visualizar las áreas cerebrales activadas.

4. **Historial de Casos y Navegación:**
   - Almacenamiento dinámico de la sesión en `st.session_state`.
   - Navegación instantánea entre casos previos desde la barra lateral.
   - Exportación de casos en formato JSON estructurado.
