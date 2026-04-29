import os
import json
import re
import io
import contextlib
import sys
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- 1. UTILITY FUNCTIONS ---

# Code to get the python code from the response of the LLM
def extract_python_code(text):
    match = re.search(r'```python\n(.*?)\n```', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # If it doesn't use markdown format, we return the raw text as a fallback
    return text.strip()

def evaluate_code(generated_code, test_cases_str):
    """
    Executes the generated code by simulating a virtual keyboard (stdin) and screen (stdout).
    Compatible with any Python 3 version.
    """
    try:
        tests = json.loads(test_cases_str)
    except Exception as e:
        return False, f"Error parsing tests: {e} ❌"
    
    for i, test in enumerate(tests):
        input_data = str(test.get('input', ''))
        expected_output = str(test.get('output', '')).strip()
        
        virtual_stdin = io.StringIO(input_data)
        virtual_stdout = io.StringIO()
        
        exec_globals = {}
        
        # Save the original system pipes
        original_stdin = sys.stdin
        original_stdout = sys.stdout
        
        try:
            # Replace the system pipes with our virtual ones
            sys.stdin = virtual_stdin
            sys.stdout = virtual_stdout
            
            # Execute the code
            exec(generated_code, exec_globals)
            
        except Exception as e:
            # If there's an error, restore the system pipes immediately
            sys.stdin = original_stdin
            sys.stdout = original_stdout
            return False, f"Execution Error in Test {i+1} ({type(e).__name__}): {e} ❌"
            
        finally:
            # No matter what happens, always restore the system to normal
            sys.stdin = original_stdin
            sys.stdout = original_stdout
                
        # Check what the code printed
        actual_output = virtual_stdout.getvalue().strip()
        
        if actual_output != expected_output:
            trunc_exp = (expected_output[:30] + '...') if len(expected_output) > 30 else expected_output
            trunc_act = (actual_output[:30] + '...') if len(actual_output) > 30 else actual_output
            return False, f"Test {i+1} Failed: Expected '{trunc_exp}', \n got '{trunc_act}' ❌"
            
    return True, "Passed all tests ✅"

# --- 2. MAIN PIPELINE ---

def run_pipeline():
    print("1. Loading LiveCodeBench...")
    dataset = load_dataset("livecodebench/code_generation_lite", split="test", trust_remote_code=True)
    
    # Testing with only 5 problems for faster debugging
    tasks = dataset.select(range(5)) 

    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    print(f"2. Loading model {model_id} on the GPU...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16
    )

    final_results = []
    passed = 0

    print("3. Starting Zero-Shot Generation and Evaluation...\n")
    for i, task in enumerate(tasks):
        qid = task.get('question_id', f'ID_{i}')
        content = task['question_content']
        tests = task['public_test_cases']
        
        print(f"---Evaluating Problem {i+1}: {qid} ---")
        
        prompt = (
            "You are an expert Python programmer. "
            "Solve the following coding problem. "
            "Output ONLY valid Python code inside a ```python ``` block. "
            "Do not provide explanations, do not provide tests. "
            f"Problem:\n{content}"
        )
        
        messages = [{"role": "user", "content": prompt}]
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text_input, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.2,
                do_sample=True
            )
        
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        clean_code = extract_python_code(generated_text)
        
        # Pass the code and tests to our improved function
        success, message = evaluate_code(clean_code, tests)
        
        if success:
            passed += 1
            
        print(f"Result: {message}\n")
        
        final_results.append({
            "question_id": qid,
            "success": success,
            "error_msg": message if not success else None,
            "generated_code": clean_code
        })

    # --- 4. FINAL REPORT ---
    total = len(tasks)
    accuracy = (passed / total) * 100
    print("=" * 50)
    print(f"BENCHMARK RESULTS")
    print(f"Total Evaluated: {total}")
    print(f"Passed (Pass@1): {passed}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("=" * 50)

    with open("benchmark_results.json", "w") as f:
        json.dump(final_results, f, indent=4)
    print("Detailed results saved to 'benchmark_results.json'")

if __name__ == "__main__":
    run_pipeline()