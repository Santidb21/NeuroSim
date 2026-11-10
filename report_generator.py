"""
Módulo Generador de Informes Médicos Estandarizados en PDF
===========================================================
Crea un documento PDF con maquetación clínica formal y profesional
utilizando ReportLab, integrando la historia técnica de MedGemma
y el dictamen de validación de Gemini API.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable,
)
from reportlab.pdfgen import canvas

from medgemma_service import InformeMedicoCompleto
from gemini_validator import DictamenValidacionGemini


class NumberedCanvas(canvas.Canvas):
    """Canvas de dos pasadas para calcular dinámicamente el número total de páginas (Pág X de Y)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        
        # Pie de página formal
        footer_text = f"NEURO//SIM — Sistema de Asistencia Clínica IA · Folio confidencial · Página {self._pageNumber} de {page_count}"
        self.drawRightString(letter[0] - 36, 26, footer_text)
        
        # Línea divisoria del pie
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(36, 38, letter[0] - 36, 38)
        self.restoreState()


def generar_pdf_informe_medico(
    informe: InformeMedicoCompleto,
    dictamen: Optional[DictamenValidacionGemini] = None
) -> bytes:
    """
    Genera un archivo PDF estructurado y estilizado en memoria (bytes).
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=48,
    )
    
    # Paleta de colores médica profesional
    C_PRIMARY = colors.HexColor("#1A365D")    # Azul institucional oscuro
    C_SECONDARY = colors.HexColor("#0D9488")  # Verde médico / Teal
    C_TEXT = colors.HexColor("#2D3748")       # Gris antracita texto
    C_MUTED = colors.HexColor("#4A5568")      # Gris secundario
    C_LIGHT_BG = colors.HexColor("#F7FAFC")   # Fondo tenue
    C_BORDER = colors.HexColor("#CBD5E1")     # Borde neutro
    C_ALERT = colors.HexColor("#DC2626")      # Rojo alerta
    C_SUCCESS = colors.HexColor("#16A34A")    # Verde validado

    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=C_PRIMARY,
        alignment=0,
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=C_MUTED,
    )

    section_header_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        textColor=C_PRIMARY,
        spaceAfter=4,
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=C_TEXT,
    )

    body_bold = ParagraphStyle(
        "BodyBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )

    badge_style = ParagraphStyle(
        "BadgeText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1,
    )

    story = []

    # =========================================================================
    # 1. ENCABEZADO INSTITUCIONAL
    # =========================================================================
    header_data = [
        [
            Paragraph("<b>NEURO//SIM · DEPARTAMENTO DE DIAGNÓSTICO CLÍNICO</b><br/>"
                      "<font size='7.5' color='#4A5568'>UNIDAD DE INTELIGENCIA MÉDICA · MODELO MEDGEMMA + VALIDACIÓN GEMINI API</font>",
                      title_style),
            Paragraph(f"<b>FOLIO:</b> {datetime.now().strftime('%Y%m%d')}-{abs(hash(informe.motivo_consulta_tecnico)) % 10000:04d}<br/>"
                      f"<b>FECHA:</b> {informe.fecha_consulta}<br/>"
                      f"<b>ESTADO:</b> PRE-DIAGNÓSTICO REVISADO",
                      subtitle_style)
        ]
    ]
    t_header = Table(header_data, colWidths=[380, 160])
    t_header.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t_header)
    story.append(HRFlowable(width="100%", thickness=1.5, color=C_PRIMARY, spaceAfter=8, spaceBefore=4))

    # =========================================================================
    # 2. FICHA TÉCNICA DEL PACIENTE
    # =========================================================================
    paciente_info = [
        [
            Paragraph("<b>Paciente:</b> " + informe.paciente_nombre, body_style),
            Paragraph("<b>Edad Estimada:</b> " + informe.edad_aprox, body_style),
            Paragraph("<b>Sexo:</b> " + informe.sexo, body_style),
            Paragraph("<b>Modalidad:</b> Tele-entrevista MedGemma", body_style),
        ]
    ]
    t_paciente = Table(paciente_info, colWidths=[160, 120, 110, 150])
    t_paciente.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), C_LIGHT_BG),
        ('BOX', (0, 0), (-1, -1), 0.5, C_BORDER),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t_paciente)
    story.append(Spacer(1, 10))

    # =========================================================================
    # 3. TRANSCRIPCIÓN TÉCNICA MÉDICA (MEDGEMMA)
    # =========================================================================
    story.append(Paragraph("I. HISTORIA CLÍNICA Y ANAMNESIS DIRIGIDA (TRANSCRIPCIÓN TÉCNICA MEDGEMMA)", section_header_style))
    
    anamnesis_rows = [
        [Paragraph("<b>Motivo de Consulta:</b>", body_bold), Paragraph(informe.motivo_consulta_tecnico, body_style)],
        [Paragraph("<b>Enfermedad Actual:</b>", body_bold), Paragraph(informe.enfermedad_actual_tecnica, body_style)],
        [Paragraph("<b>Antecedentes Relevantes:</b>", body_bold), Paragraph(informe.antecedentes_relevantes, body_style)],
        [Paragraph("<b>Revisión por Sistemas:</b>", body_bold), Paragraph(informe.revision_por_sistemas, body_style)],
    ]
    t_anamnesis = Table(anamnesis_rows, colWidths=[140, 400])
    t_anamnesis.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, -2), 0.5, colors.HexColor("#EDF2F7")),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
    ]))
    story.append(t_anamnesis)
    story.append(Spacer(1, 10))

    # =========================================================================
    # 4. PRE-DIAGNÓSTICO PRINCIPAL Y DIAGNÓSTICOS DIFERENCIALES
    # =========================================================================
    story.append(Paragraph("II. PRE-DIAGNÓSTICO E HIPÓTESIS DIFERENCIALES", section_header_style))
    
    cie_badge = f" [CIE-10: {informe.cie_10_tentativo}]" if informe.cie_10_tentativo else ""
    diag_box = [
        [
            Paragraph(f"<b>IMPRESIÓN DIAGNÓSTICA PRINCIPAL (PRE-DIAGNÓSTICO):</b><br/>"
                      f"<font size='10' color='#1A365D'><b>{informe.pre_diagnostico_principal}</b>{cie_badge}</font>", body_style)
        ]
    ]
    t_diag_box = Table(diag_box, colWidths=[540])
    t_diag_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ('BOX', (0, 0), (-1, -1), 1.0, colors.HexColor("#3B82F6")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(t_diag_box)
    story.append(Spacer(1, 6))

    # Tabla de diagnósticos diferenciales
    if informe.diagnosticos_diferenciales:
        diff_rows = [
            [
                Paragraph("<b>Diagnóstico Alternativo</b>", body_bold),
                Paragraph("<b>Probabilidad</b>", body_bold),
                Paragraph("<b>Fundamento Semiocínico / Fisiopatológico</b>", body_bold)
            ]
        ]
        for d in informe.diagnosticos_diferenciales:
            # Color del badge según probabilidad
            prob_color = "#DC2626" if "alta" in d.probabilidad.lower() else "#D97706" if "moderada" in d.probabilidad.lower() else "#2563EB"
            diff_rows.append([
                Paragraph(f"<b>{d.diagnostico}</b>", body_style),
                Paragraph(f"<font color='{prob_color}'><b>{d.probabilidad}</b></font>", body_style),
                Paragraph(d.justificacion, body_style)
            ])
        t_diff = Table(diff_rows, colWidths=[160, 80, 300])
        t_diff.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ('BOX', (0, 0), (-1, -1), 0.5, C_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(t_diff)
    story.append(Spacer(1, 10))

    # =========================================================================
    # 5. PLAN DE PRUEBAS COMPLEMENTARIAS
    # =========================================================================
    if informe.pruebas_diagnosticas:
        story.append(Paragraph("III. PROTOCOLO DE ESTUDIOS PARACLÍNICOS RECOMENDADOS", section_header_style))
        pruebas_rows = [
            [
                Paragraph("<b>Tipo</b>", body_bold),
                Paragraph("<b>Estudio Sugerido</b>", body_bold),
                Paragraph("<b>Justificación Clínica</b>", body_bold),
                Paragraph("<b>Prioridad</b>", body_bold)
            ]
        ]
        for p in informe.pruebas_diagnosticas:
            urg_color = "#DC2626" if "inmediata" in p.urgencia.lower() else "#D97706" if "prioritaria" in p.urgencia.lower() else "#16A34A"
            pruebas_rows.append([
                Paragraph(p.tipo, body_style),
                Paragraph(f"<b>{p.nombre}</b>", body_style),
                Paragraph(p.justificacion_clinica, body_style),
                Paragraph(f"<font color='{urg_color}'><b>{p.urgencia}</b></font>", body_style)
            ])
        t_pruebas = Table(pruebas_rows, colWidths=[90, 160, 210, 80])
        t_pruebas.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ('BOX', (0, 0), (-1, -1), 0.5, C_BORDER),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(t_pruebas)
        story.append(Spacer(1, 10))

    # =========================================================================
    # 6. TRATAMIENTO SUGERIDO Y SIGNOS DE ALARMA
    # =========================================================================
    story.append(Paragraph("IV. PLAN TERAPÉUTICO SUGERIDO Y SIGNOS DE ALERTA", section_header_style))
    
    medidas_str = "<br/>• ".join([""] + (informe.plan_tratamiento.medidas_generales or ["Medidas de higiene y reposo según evolución"]))
    farmacos_str = "<br/>• ".join([""] + (informe.plan_tratamiento.farmacos_sugeridos or ["Sintomático según prescripción médica directa"]))
    alarmas_str = "<br/>⚠️ ".join([""] + (informe.plan_tratamiento.signos_de_alarma or ["Empeoramiento rápido o afectación del estado general"]))

    tx_rows = [
        [Paragraph("<b>Medidas No Farmacológicas:</b>", body_bold), Paragraph(medidas_str.lstrip("<br/>"), body_style)],
        [Paragraph("<b>Terapéutica Orientativa:</b>", body_bold), Paragraph(farmacos_str.lstrip("<br/>"), body_style)],
        [Paragraph("<b>Signos de Alarma (Urgencias):</b>", body_bold), Paragraph(f"<font color='#DC2626'>{alarmas_str.lstrip('<br/>')}</font>", body_style)],
        [Paragraph("<b>Recomendación de Derivación:</b>", body_bold), Paragraph(informe.plan_tratamiento.recomendacion_derivacion or "Consulta presencial", body_style)],
    ]
    t_tx = Table(tx_rows, colWidths=[160, 380])
    t_tx.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, -2), 0.5, colors.HexColor("#EDF2F7")),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
    ]))
    story.append(t_tx)
    story.append(Spacer(1, 10))

    # =========================================================================
    # 7. CERTIFICADO DE VALIDACIÓN CLÍNICA (GEMINI API)
    # =========================================================================
    if dictamen:
        story.append(Paragraph("V. DICTAMEN DE AUDITORÍA Y VALIDACIÓN CLÍNICA (GEMINI API)", section_header_style))
        
        status_color = "#16A34A" if "SATISFACTORIA" in dictamen.estado_dictamen else "#D97706"
        puntos_fuertes_str = "<br/>✓ ".join([""] + dictamen.puntos_fuertes)
        precauciones_str = "<br/>• ".join([""] + dictamen.alertas_y_precauciones)
        
        val_box = [
            [
                Paragraph(f"<b>SELLO DE VALIDACIÓN:</b> <font color='{status_color}'><b>{dictamen.estado_dictamen}</b></font><br/>"
                          f"<b>Índice de Concordancia Técnica:</b> <font size='9' color='{status_color}'><b>{dictamen.concordancia_porcentaje:.1f}%</b></font> &nbsp;|&nbsp; "
                          f"<b>Nivel de Seguridad:</b> <b>{dictamen.nivel_seguridad}</b> &nbsp;|&nbsp; "
                          f"<b>Código Auditoría:</b> <code>{dictamen.sello_seguridad_ia}</code><br/><br/>"
                          f"<b>Dictamen Auditor:</b> {dictamen.resumen_auditoria}<br/>"
                          f"<b>Puntos Clínicos Convalidados:</b>{puntos_fuertes_str}<br/>"
                          f"<b>Precauciones / Observaciones de Seguridad:</b><font color='#B91C1C'>{precauciones_str}</font>", body_style)
            ]
        ]
        t_val = Table(val_box, colWidths=[540])
        t_val.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F0FDF4") if "SATISFACTORIA" in dictamen.estado_dictamen else colors.HexColor("#FFFBEB")),
            ('BOX', (0, 0), (-1, -1), 1.0, colors.HexColor(status_color)),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ]))
        story.append(t_val)
        story.append(Spacer(1, 10))

    # =========================================================================
    # 8. DESCARGO MÉDICO-LEGAL OBLIGATORIO
    # =========================================================================
    disclaimer_text = (
        "<b>AVISO Y DESCARGO DE RESPONSABILIDAD MÉDICO-LEGAL:</b><br/>"
        "Este documento constituye un pre-diagnóstico y orientación clínica generados de manera experimental mediante modelos de Inteligencia Artificial (MedGemma y Gemini API) con fines de simulación, educación y soporte asistencial preliminar. "
        "No sustituye la exploración física presencial, el criterio clínico directo de un médico colegiado ni constituye una prescripción facultativa vinculante. "
        "En presencia de síntomas graves o de evolución rápida, acuda inmediatamente a un centro de urgencias médicas."
    )
    story.append(KeepTogether([
        HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=4, spaceBefore=4),
        Paragraph(disclaimer_text, ParagraphStyle("Disc", parent=styles["Normal"], fontName="Helvetica", fontSize=7, leading=9.5, textColor=colors.HexColor("#64748B"))),
    ]))

    # Compilar el documento
    doc.build(story, canvasmaker=NumberedCanvas)
    buffer.seek(0)
    return buffer.getvalue()

