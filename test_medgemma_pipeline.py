"""
Tests unitarios del flujo clínico: MedGemma + Gemini Validator + Report Generator
"""

import os
from medgemma_service import (
    generar_siguiente_pregunta_medgemma,
    generar_informe_clinico_medgemma,
    determinar_fase_actual,
    InformeMedicoCompleto,
    FASES_ENTREVISTA,
)
from gemini_validator import (
    validar_prediagnostico_con_gemini,
    DictamenValidacionGemini,
)
from report_generator import (
    generar_pdf_informe_medico,
)


def test_anamnesis_phases():
    fase_0 = determinar_fase_actual(0)
    assert fase_0["id"] == "motivo"

    fase_2 = determinar_fase_actual(2)
    assert fase_2["id"] == "semiologia"

    fase_4 = determinar_fase_actual(4)
    assert fase_4["id"] == "antecedentes"

    fase_6 = determinar_fase_actual(6)
    assert fase_6["id"] == "sistemas"

    fase_8 = determinar_fase_actual(8)
    assert fase_8["id"] == "conclusion"


def test_question_generation_fallback():
    chat = []
    q0, puede_sintetizar = generar_siguiente_pregunta_medgemma(chat, api_key="")
    assert "MedGemma" in q0 or "motivo" in q0
    assert puede_sintetizar is False

    chat.append({"role": "assistant", "content": q0})
    chat.append({"role": "user", "content": "Tengo dolor de cabeza muy fuerte."})
    q1, _ = generar_siguiente_pregunta_medgemma(chat, api_key="")
    assert len(q1) > 10

    chat.append({"role": "assistant", "content": q1})
    chat.append({"role": "user", "content": "Lleva 10 horas, intensidad 8/10."})
    chat.append({"role": "user", "content": "No tengo antecedentes."})
    chat.append({"role": "user", "content": "No tengo fiebre."})
    _, puede_sint = generar_siguiente_pregunta_medgemma(chat, api_key="")
    assert puede_sint is True


def test_clinical_report_generation_migraine():
    chat = [
        {"role": "user", "content": "Tengo cefalea pulsátil en la sien izquierda con fotofobia intensa y náuseas."}
    ]
    informe = generar_informe_clinico_medgemma(chat, api_key="")
    assert isinstance(informe, InformeMedicoCompleto)
    assert "migraña" in informe.pre_diagnostico_principal.lower() or "cefalea" in informe.pre_diagnostico_principal.lower()
    assert len(informe.diagnosticos_diferenciales) >= 1
    assert len(informe.pruebas_diagnosticas) >= 1
    assert len(informe.plan_tratamiento.signos_de_alarma) >= 1


def test_gemini_validation_audit():
    chat = [
        {"role": "user", "content": "Dolor torácico opresivo con irradiación a mandíbula y sudor frío."}
    ]
    informe = generar_informe_clinico_medgemma(chat, api_key="")
    dictamen = validar_prediagnostico_con_gemini(informe, api_key="")
    assert isinstance(dictamen, DictamenValidacionGemini)
    assert dictamen.concordancia_porcentaje > 70.0
    assert dictamen.nivel_seguridad in ("ALTO", "MODERADO", "PRECAUCIÓN")
    assert len(dictamen.alertas_y_precauciones) >= 1


def test_standardized_pdf_generation():
    chat = [
        {"role": "user", "content": "Astenia intensa, insomnio y contracturas musculares por sobrecarga de trabajo."}
    ]
    informe = generar_informe_clinico_medgemma(chat, api_key="")
    dictamen = validar_prediagnostico_con_gemini(informe, api_key="")
    pdf_bytes = generar_pdf_informe_medico(informe, dictamen)
    
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000
    assert pdf_bytes.startswith(b"%PDF")
    print(f"Test completado: PDF generado con {len(pdf_bytes)} bytes.")


if __name__ == "__main__":
    test_anamnesis_phases()
    print("test_anamnesis_phases: PASSED")
    test_question_generation_fallback()
    print("test_question_generation_fallback: PASSED")
    test_clinical_report_generation_migraine()
    print("test_clinical_report_generation_migraine: PASSED")
    test_gemini_validation_audit()
    print("test_gemini_validation_audit: PASSED")
    test_standardized_pdf_generation()
    print("test_standardized_pdf_generation: PASSED")
    print("\nTODOS LOS TESTS COMPLETADOS SATISFACTORIAMENTE.")

