from smolagents import tool

@tool
def verify_solution(generated_code: str, test_case: str) -> str:
    """
    Ejecuta el código generado junto con un caso de prueba y devuelve el resultado.
    Args:
        generated_code: El código que el agente ha escrito.
        test_case: El código de prueba (assert) para verificar la solución.
    """
    # Combinamos el código con el test
    full_code = f"{generated_code}\n{test_case}"
    
    try:
        # Ejecutamos el código en un entorno local
        # Nota: En producción usaríamos algo más seguro, pero para el benchmark sirve
        exec(full_code)
        return "✅ Success: All tests passed!"
    except Exception as e:
        return f"❌ Failure: {type(e).__name__}: {str(e)}"