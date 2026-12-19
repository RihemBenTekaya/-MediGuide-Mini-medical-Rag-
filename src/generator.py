"""
Generator Module for MediGuide
Generates grounded medical answers using Ollama (local LLM) with patient-safety guardrails
"""

import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import requests
import json


class MedicalAnswerGenerator:
    """Generate patient-friendly medical answers with safety guardrails using Ollama"""
    
    def __init__(self, 
                 model_name: str = "llama3.1:8b",
                 temperature: float = 0.3,
                 max_tokens: int = 1024,
                 ollama_url: str = "http://localhost:11434"):
        """
        Initialize the medical answer generator with Ollama
        
        Args:
            model_name: Name of the Ollama model to use
            temperature: Temperature for generation (lower = more deterministic)
            max_tokens: Maximum tokens in response
            ollama_url: URL of Ollama API
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ollama_url = ollama_url
        
        # Test Ollama connection
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                if model_name not in model_names:
                    print(f"⚠️ Warning: Model '{model_name}' not found in Ollama")
                    print(f"   Available models: {', '.join(model_names)}")
                else:
                    print(f"✓ Medical Answer Generator initialized (Ollama)")
                    print(f"  Model: {self.model_name}")
                    print(f"  Temperature: {self.temperature}")
            else:
                raise ConnectionError("Could not connect to Ollama")
        except Exception as e:
            print(f"⚠️ Warning: Could not verify Ollama connection: {e}")
            print(f"   Make sure Ollama is running: 'ollama serve'")
            print(f"   Continuing anyway...")
    
    def _create_system_prompt(self, language: str = "auto") -> str:
        """
        Create system prompt with medical safety guidelines
        
        Args:
            language: Response language ('en', 'fr', or 'auto')
            
        Returns:
            System prompt string
        """
        base_prompt = """You are MediGuide, a helpful medical information assistant designed for patients and the general public.

Your role is to provide clear, accurate medical information based on the provided context documents. You must:

1. **Answer based ONLY on the provided context** - Do not use external knowledge
2. **Use simple, patient-friendly language** - Avoid complex medical jargon when possible
3. **Be honest about limitations** - If information is not in the context, clearly say so
4. **Include appropriate disclaimers** when necessary:
   - "This information is for educational purposes only"
   - "Please consult a healthcare professional for personalized medical advice"
   - "If you experience severe symptoms, seek immediate medical attention"

5. **Safety guardrails** - You must NEVER:
   - Provide personalized medical diagnoses
   - Prescribe medications or treatments
   - Give advice that could harm patients
   - Contradict established medical consensus
   - Encourage self-medication without professional guidance

6. **Response format**:
   - Start with a direct answer to the question
   - Provide clear explanations using the context
   - Mention when professional consultation is recommended
   - End with relevant sources used (Document numbers)

7. **Emergency detection**: If the question suggests a medical emergency (severe pain, difficulty breathing, chest pain, etc.), immediately advise seeking emergency medical care."""
        
        if language == "fr":
            base_prompt += "\n\n8. **Language**: Respond in French (français) with clear, accessible medical terminology."
        elif language == "en":
            base_prompt += "\n\n8. **Language**: Respond in English with clear, accessible medical terminology."
        else:
            base_prompt += "\n\n8. **Language**: Detect the question language and respond in the same language."
        
        return base_prompt
    
    def _create_user_prompt(self, 
                           question: str, 
                           context: str,
                           sources: List[Dict[str, Any]]) -> str:
        """
        Create user prompt with question and retrieved context
        
        Args:
            question: User's question
            context: Retrieved context documents
            sources: List of source information
            
        Returns:
            Formatted user prompt
        """
        # Format sources information
        sources_info = "\n".join([
            f"- Document {i+1}: {src.get('source', 'Unknown')} (Score: {src.get('score', 0):.2f})"
            for i, src in enumerate(sources)
        ])
        
        prompt = f"""**Retrieved Context:**

{context}

**Available Sources:**
{sources_info}

**Patient Question:**
{question}

**Instructions:**
Based ONLY on the context provided above, answer the patient's question clearly and safely. If the information is not in the context, say so explicitly. Always cite which documents you used (by number)."""
        
        return prompt
    
    def generate_answer(self,
                       question: str,
                       context: str,
                       sources: List[Dict[str, Any]],
                       language: str = "auto",
                       stream: bool = False) -> Dict[str, Any]:
        """
        Generate an answer using Ollama
        
        Args:
            question: User's question
            context: Retrieved context from documents
            sources: List of source metadata
            language: Response language ('en', 'fr', or 'auto')
            stream: Whether to stream the response
            
        Returns:
            Dictionary with answer, metadata, and usage info
        """
        # Create prompts
        system_prompt = self._create_system_prompt(language=language)
        user_prompt = self._create_user_prompt(question, context, sources)
        
        try:
            # Call Ollama API
            payload = {
                "model": self.model_name,
                "prompt": f"{system_prompt}\n\n{user_prompt}",
                "temperature": self.temperature,
                "stream": stream,
                "options": {
                    "num_predict": self.max_tokens
                }
            }
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=120
            )
            
            if response.status_code != 200:
                raise Exception(f"Ollama API error: {response.text}")
            
            if stream:
                # Return generator for streaming
                return self._stream_response(response, question, sources)
            else:
                # Parse response
                result = response.json()
                answer = result.get('response', '')
                
                # Get usage information (if available)
                usage = {
                    'prompt_tokens': result.get('prompt_eval_count', 0),
                    'completion_tokens': result.get('eval_count', 0),
                    'total_tokens': result.get('prompt_eval_count', 0) + result.get('eval_count', 0)
                }
                
                return {
                    'question': question,
                    'answer': answer,
                    'sources': sources,
                    'model': self.model_name,
                    'usage': usage,
                    'language': language
                }
                
        except Exception as e:
            return {
                'question': question,
                'answer': f"Error generating answer: {str(e)}",
                'sources': sources,
                'error': str(e)
            }
    
    def _stream_response(self, response, question: str, sources: List[Dict[str, Any]]):
        """
        Stream response chunks
        
        Args:
            response: Groq streaming response
            question: Original question
            sources: Source metadata
            
        Yields:
            Response chunks
        """
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield {
                    'chunk': chunk.choices[0].delta.content,
                    'question': question,
                    'sources': sources
                }
    
    def detect_emergency(self, question: str) -> bool:
        """
        Detect potential medical emergency keywords
        
        Args:
            question: User's question
            
        Returns:
            True if emergency keywords detected
        """
        emergency_keywords = [
            'chest pain', 'difficulty breathing', 'can\'t breathe',
            'severe pain', 'bleeding heavily', 'unconscious',
            'heart attack', 'stroke', 'seizure',
            'douleur thoracique', 'difficulté à respirer', 
            'douleur sévère', 'saignement abondant',
            'crise cardiaque', 'AVC', 'convulsion'
        ]
        
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in emergency_keywords)
    
    def generate_emergency_response(self, question: str, language: str = "auto") -> str:
        """
        Generate immediate emergency response
        
        Args:
            question: User's question
            language: Response language
            
        Returns:
            Emergency response message
        """
        if language == "fr":
            return """⚠️ URGENCE MÉDICALE DÉTECTÉE

Votre question suggère une situation potentiellement urgente. 

**ACTION IMMÉDIATE REQUISE:**
- Appelez le 15 (SAMU) ou le 112 (numéro d'urgence européen)
- Si possible, rendez-vous aux urgences les plus proches
- Ne prenez pas de décisions médicales basées sur des informations en ligne

Cette application fournit uniquement des informations générales et ne peut pas gérer les urgences médicales.

**En cas de danger immédiat, appelez les secours immédiatement.**"""
        else:
            return """⚠️ MEDICAL EMERGENCY DETECTED

Your question suggests a potentially urgent medical situation.

**IMMEDIATE ACTION REQUIRED:**
- Call 911 (US) or your local emergency number
- Go to the nearest emergency room if possible
- Do not make medical decisions based on online information

This application provides general information only and cannot handle medical emergencies.

**If you are in immediate danger, call emergency services now.**"""
    
    def add_safety_disclaimer(self, answer: str, language: str = "auto") -> str:
        """
        Add safety disclaimer to answer
        
        Args:
            answer: Generated answer
            language: Response language
            
        Returns:
            Answer with disclaimer
        """
        if language == "fr":
            disclaimer = """\n\n---
**Note importante:** Cette information est fournie à titre éducatif uniquement. Elle ne remplace pas l'avis d'un professionnel de santé qualifié. Consultez toujours un médecin pour des conseils médicaux personnalisés."""
        else:
            disclaimer = """\n\n---
**Important note:** This information is provided for educational purposes only. It does not replace advice from a qualified healthcare professional. Always consult a doctor for personalized medical advice."""
        
        return answer + disclaimer


def main():
    """Main function to demonstrate usage"""
    
    print("=" * 60)
    print("MediGuide - Answer Generation (Ollama)")
    print("=" * 60)
    
    # Initialize generator
    generator = MedicalAnswerGenerator(
        model_name="llama3.1:8b",
        temperature=0.3
    )
    
    # Test questions
    test_cases = [
        {
            'question': "What are the symptoms of anemia?",
            'language': 'en',
            'context': """[Document 1]
Anemia is a condition in which you lack enough healthy red blood cells to carry adequate oxygen to your body's tissues. Having anemia can make you feel tired and weak.

Common symptoms of anemia include:
- Fatigue and weakness
- Pale or yellowish skin
- Irregular heartbeats
- Shortness of breath
- Dizziness or lightheadedness
- Chest pain
- Cold hands and feet
- Headaches

[Document 2]
Iron deficiency anemia is the most common type of anemia. It occurs when your body doesn't have enough iron to produce hemoglobin. Treatment typically involves iron supplements and dietary changes.""",
            'sources': [
                {'rank': 1, 'score': 0.92, 'source': 'MedQuAD', 'question_type': 'symptoms'},
                {'rank': 2, 'score': 0.85, 'source': 'MedQuAD', 'question_type': 'information'}
            ]
        },
        {
            'question': "Quels sont les symptômes de l'anémie ?",
            'language': 'fr',
            'context': """[Document 1]
Anemia is a condition in which you lack enough healthy red blood cells to carry adequate oxygen to your body's tissues.

Common symptoms include fatigue, weakness, pale skin, shortness of breath, and dizziness.

[Document 2]
Iron deficiency anemia is treated with iron supplements and dietary changes including iron-rich foods.""",
            'sources': [
                {'rank': 1, 'score': 0.88, 'source': 'MedQuAD', 'question_type': 'symptoms'}
            ]
        }
    ]
    
    # Test answer generation
    for i, test_case in enumerate(test_cases):
        print(f"\n{'=' * 60}")
        print(f"Test Case {i+1}")
        print('=' * 60)
        print(f"Question: {test_case['question']}")
        print(f"Language: {test_case['language']}")
        
        # Check for emergency
        if generator.detect_emergency(test_case['question']):
            print("\n⚠️ Emergency detected!")
            response = generator.generate_emergency_response(
                test_case['question'],
                language=test_case['language']
            )
            print(f"\n{response}")
            continue
        
        # Generate answer
        print("\nGenerating answer...")
        result = generator.generate_answer(
            question=test_case['question'],
            context=test_case['context'],
            sources=test_case['sources'],
            language=test_case['language']
        )
        
        # Display result
        print(f"\n--- Generated Answer ---")
        print(result['answer'])
        
        # Add disclaimer
        answer_with_disclaimer = generator.add_safety_disclaimer(
            result['answer'],
            language=test_case['language']
        )
        
        print(f"\n--- With Safety Disclaimer ---")
        print(answer_with_disclaimer[-200:])  # Show last part with disclaimer
        
        print(f"\n--- Metadata ---")
        print(f"Model: {result.get('model', 'unknown')}")
        if 'usage' in result:
            print(f"Tokens used: {result['usage']['total_tokens']}")
            print(f"  Prompt: {result['usage']['prompt_tokens']}")
            print(f"  Completion: {result['usage']['completion_tokens']}")
        
        print(f"\nSources used: {len(result['sources'])}")
        for src in result['sources']:
            print(f"  - {src['source']} (score: {src['score']:.2f})")
    
    # Test emergency detection
    print(f"\n{'=' * 60}")
    print("Emergency Detection Test")
    print('=' * 60)
    
    emergency_questions = [
        "I have severe chest pain",
        "Je ne peux pas respirer",
        "What is diabetes?"
    ]
    
    for question in emergency_questions:
        is_emergency = generator.detect_emergency(question)
        print(f"\n'{question}'")
        print(f"  Emergency: {'YES ⚠️' if is_emergency else 'NO ✓'}")
    
    print("\n✓ Answer generation testing completed!")


if __name__ == "__main__":
    main()
