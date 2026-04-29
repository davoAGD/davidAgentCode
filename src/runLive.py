import sys
import os
from datasets import load_dataset
import smolagents
from smolagents import CodeAgent, TransformersModel

# Asegurar rutas para tools.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from tools import verify_solution 
except ImportError:
    verify_solution = None

def run_experiment():
    print("📥 Cargando retos de LiveCodeBench...")
    dataset = load_dataset("livecodebench/code_generation_lite", split="test", trust_remote_code=True)
    retos = dataset.select(range(5)) 

    # 1. Definir el modelo
    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    print(f"🚀 Cargando {model_id} en la GPU (la primera vez descargará ~14GB de pesos)...")
    
    # 2. Inicializar el modelo local
    # smolagents usará 'accelerate' bajo el capó para cargarlo en la GPU asignada
    model = TransformersModel(
        model_id=model_id,
        device_map="auto" 
    )

    # 3. Crear el agente
    agent = CodeAgent(
        tools=[verify_solution] if verify_solution else [], 
        model=model,
        add_base_tools=False
    )

    print(f"🤖 Agente listo y corriendo localmente.\n")

    for i, reto in enumerate(retos):
        qid = reto.get('question_id', 'N/A')
        print(f"--- 📝 RETO {i+1}: {qid} ---")
        prompt = f"Resuelve este problema de Python:\n{reto['question_content']}\n\nTests: {reto['public_test_cases']}"

        try:
            resultado = agent.run(prompt)
            print(f"✅ Respuesta:\n{resultado}")
        except Exception as e:
            print(f"❌ Error: {e}")
        print("-" * 50)

if __name__ == "__main__":
    run_experiment()