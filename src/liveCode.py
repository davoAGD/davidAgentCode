from datasets import load_dataset

def cargar_livecode():
    print("🚀 Cargando LiveCodeBench (lite)...")
    
    dataset = load_dataset(
        "livecodebench/code_generation_lite", 
        split="test",
        trust_remote_code=True
    )
    
    print(f"✅ Dataset cargado. Total de retos: {len(dataset)}")
    
    # Inspeccionamos el primer ejemplo
    ejemplo = dataset[0]
    
    # Imprimimos las llaves disponibles para saber cómo se llaman
    print(f"DEBUG: Las columnas disponibles son: {ejemplo.keys()}")
    
    print("\n" + "="*50)
    # En LiveCodeBench la identificación suele ser 'question_id' o similar
    # Intentamos obtener el ID, si no existe ponemos 'N/A'
    qid = ejemplo.get('question_id', ejemplo.get('id', 'Desconocido'))
    print(f"ID DEL RETO: {qid}")
    print("="*50)
    
    print("\n📝 ENUNCIADO:")
    # La columna del texto se llama 'question_content'
    print(ejemplo['question_content'][:500] + "...") 
    print("\n" + "="*50)

if __name__ == "__main__":
    cargar_livecode()