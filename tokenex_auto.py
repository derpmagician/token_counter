# tokenizers_auto.py - Versión con cálculos automáticos

import os
import sys
import argparse
import sentencepiece as spm
import tiktoken
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from transformers import BertTokenizer
import tempfile
from pathlib import Path

def cargar_texto(archivo_path=None):
    """Carga texto desde archivo o usa texto por defecto"""
    if archivo_path and os.path.exists(archivo_path):
        try:
            with open(archivo_path, 'r', encoding='utf-8') as f:
                texto = f.read()
            print(f"✅ Texto cargado desde: {archivo_path}")
            print(f"📄 Tamaño del archivo: {len(texto)} caracteres")
            return texto
        except Exception as e:
            print(f"❌ Error al leer el archivo {archivo_path}: {e}")
            print("🔄 Usando texto por defecto...")
            return get_default_text()
    else:
        if archivo_path:
            print(f"❌ Archivo no encontrado: {archivo_path}")
            print("🔄 Usando texto por defecto...")
        return get_default_text()

def get_default_text():
    """Retorna el texto por defecto"""
    return """El procesamiento de lenguaje natural (PLN) es una rama de la inteligencia artificial 
que se centra en la interacción entre las computadoras y el lenguaje humano. Los tokenizadores 
son herramientas fundamentales en PLN que dividen el texto en unidades más pequeñas llamadas 
tokens. Estos tokens pueden ser palabras, subpalabras o incluso caracteres individuales. 
Different tokenization methods like BPE, WordPiece, and SentencePiece have been developed 
to handle various languages and improve model performance. Modern language models rely heavily 
on effective tokenization strategies to understand and generate human-like text."""

def validar_texto_minimo(text):
    """Valida si el texto cumple los mínimos para cada tokenizador"""
    stats = {
        'caracteres': len(text),
        'palabras': len(text.split()),
        'palabras_unicas': len(set(text.split())),
        'caracteres_unicos': len(set(text))
    }
    
    # Definir requisitos mínimos por tokenizador
    requisitos = {
        "SentencePiece Auto": {
            'caracteres': 100,
            'palabras': 15,
            'palabras_unicas': 7,
            'caracteres_unicos': 20
        },
        "BPE Auto (Hugging Face)": {
            'caracteres': 50,
            'palabras': 10,
            'palabras_unicas': 5,
            'caracteres_unicos': 15
        },
        "WordPiece Auto": {
            'caracteres': 100,
            'palabras': 15,
            'palabras_unicas': 7,
            'caracteres_unicos': 20
        },
        "ByteLevel Auto": {
            'caracteres': 30,
            'palabras': 5,
            'palabras_unicas': 3,
            'caracteres_unicos': 10
        },
        "TikToken (OpenAI)": {
            'caracteres': 1,
            'palabras': 1,
            'palabras_unicas': 1,
            'caracteres_unicos': 1
        },
        "Hybrid Auto": {
            'caracteres': 20,
            'palabras': 3,
            'palabras_unicas': 2,
            'caracteres_unicos': 8
        }
    }
    
    print("🔍 VALIDACIÓN DE REQUISITOS MÍNIMOS:")
    print("-" * 50)
    print(f"📊 Tu texto tiene:")
    print(f"   • {stats['caracteres']} caracteres")
    print(f"   • {stats['palabras']} palabras")
    print(f"   • {stats['palabras_unicas']} palabras únicas")
    print(f"   • {stats['caracteres_unicos']} caracteres únicos")
    
    print("\n✅ COMPATIBILIDAD POR TOKENIZADOR:")
    print("-" * 50)
    tokenizers_compatibles = []
    tokenizers_incompatibles = []
    
    for tokenizer, reqs in requisitos.items():
        compatible = all(stats[key] >= reqs[key] for key in reqs)
        status = "✅" if compatible else "❌"
        print(f"{status} {tokenizer}")
        
        if not compatible:
            faltantes = []
            for key, min_val in reqs.items():
                if stats[key] < min_val:
                    faltante = min_val - stats[key]
                    faltantes.append(f"{faltante} {key.replace('_', ' ')}")
            print(f"      ⚠️  Faltan: {', '.join(faltantes)}")
            tokenizers_incompatibles.append(tokenizer)
        else:
            tokenizers_compatibles.append(tokenizer)
    
    # Mostrar recomendaciones si hay problemas
    if tokenizers_incompatibles:
        print(f"\n💡 RECOMENDACIONES PARA MEJORAR:")
        print("-" * 40)
        
        # Calcular qué falta para el más exigente
        max_reqs = {}
        for reqs in requisitos.values():
            for key, val in reqs.items():
                max_reqs[key] = max(max_reqs.get(key, 0), val)
        
        for key, min_val in max_reqs.items():
            if stats[key] < min_val:
                faltante = min_val - stats[key]
                key_name = key.replace('_', ' ')
                print(f"   • Agregar al menos {faltante} {key_name} más")
        
        print(f"\n📝 TEXTO MÍNIMO RECOMENDADO:")
        print(generar_texto_minimo())
    
    return tokenizers_compatibles, stats, tokenizers_incompatibles

def generar_texto_minimo():
    """Genera un ejemplo de texto que cumple todos los requisitos mínimos"""
    return """Ejemplo de texto mínimo para tokenización:

El procesamiento de lenguaje natural (NLP) es fundamental en inteligencia artificial. 
Los tokenizadores dividen texto en unidades llamadas tokens. Diferentes métodos como 
BPE, WordPiece y SentencePiece han sido desarrollados para manejar varios idiomas.

Natural language processing tokenizers work by splitting text into smaller pieces. 
Different algorithms like Byte-Pair Encoding and WordPiece help improve model 
performance across multiple languages and domains.

Este texto contiene suficiente diversidad de palabras, caracteres y estructura 
para que todos los tokenizadores funcionen correctamente."""

def filtrar_metodos_compatibles(methods, tokenizers_compatibles):
    """Filtra los métodos para ejecutar solo los compatibles"""
    methods_filtrados = {}
    
    for name, func in methods.items():
        if name in tokenizers_compatibles:
            methods_filtrados[name] = func
        else:
            print(f"⏭️  Omitiendo {name} (texto insuficiente)")
    
    return methods_filtrados

# =======================
# 1. BPE Auto (Hugging Face)
# =======================
def bpe_auto_tokenizer(text):
    """BPE con parámetros calculados automáticamente"""
    # Calcular vocab_size automáticamente basado en estadísticas del texto
    words = text.split()
    unique_words = len(set(words))
    
    # Heurística automática: 1.5x palabras únicas + margen
    auto_vocab_size = min(max(100, int(unique_words * 1.5 + 50)), 1000)
    
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    trainer = trainers.BpeTrainer(
        vocab_size=auto_vocab_size,
        min_frequency=1,  # Auto-ajustado
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        continuing_subword_prefix="##",
        end_of_word_suffix="</w>"
    )
    
    tokenizer.train_from_iterator([text], trainer)
    encoding = tokenizer.encode(text)
    return encoding.tokens, len(encoding.tokens)

# =======================
# 2. SentencePiece Auto
# =======================
def sentencepiece_auto(text):
    """SentencePiece con configuración automática inteligente"""
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as f:
        f.write(text)
        temp_file = f.name
    
    try:
        # Análisis automático del texto
        unique_chars = len(set(text))
        text_length = len(text)
        words = text.split()
        unique_words = len(set(words))
        
        # Cálculo automático de vocab_size
        if text_length < 1000:
            vocab_size = min(200, unique_chars * 3)
        elif text_length < 5000:
            vocab_size = min(500, unique_words + unique_chars)
        else:
            vocab_size = min(1000, unique_words * 2)
        
        vocab_size = max(100, vocab_size)  # Mínimo garantizado
        
        # Character coverage automático
        char_diversity = unique_chars / text_length
        if char_diversity > 0.3:
            coverage = 0.98
        else:
            coverage = 0.9999
        
        model_prefix = 'sp_auto'
        
        # Entrenar con parámetros automáticos
        cmd = f'--input={temp_file} --model_prefix={model_prefix} --vocab_size={vocab_size} --character_coverage={coverage} --model_type=unigram --normalization_rule_name=identity'
        spm.SentencePieceTrainer.Train(cmd)
        
        # Cargar y tokenizar
        sp = spm.SentencePieceProcessor()
        sp.load(f"{model_prefix}.model")
        tokens = sp.encode_as_pieces(text)
        
        # Limpiar archivos temporales
        for ext in ['.model', '.vocab']:
            if os.path.exists(f"{model_prefix}{ext}"):
                os.remove(f"{model_prefix}{ext}")
        
        return tokens, len(tokens)
        
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

# =======================
# 3. ByteLevel Auto (GPT-style)
# =======================
def byte_level_auto(text):
    """ByteLevel BPE con ajuste automático de parámetros"""
    # Análisis automático
    byte_len = len(text.encode('utf-8'))
    unique_bytes = len(set(text.encode('utf-8')))
    
    # Vocab size automático para byte-level
    vocab_size = min(max(256, unique_bytes * 2), 2000)
    
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.normalizer = normalizers.NFKC()
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<|endoftext|>"],
        continuing_subword_prefix="",
        end_of_word_suffix=""
    )
    
    tokenizer.train_from_iterator([text], trainer)
    encoding = tokenizer.encode(text)
    return encoding.tokens, len(encoding.tokens)

# =======================
# 4. WordPiece Auto
# =======================
def wordpiece_auto(text):
    """WordPiece con parámetros automáticos basados en el texto"""
    words = text.lower().split()
    unique_words = len(set(words))
    avg_word_len = sum(len(word) for word in words) / len(words) if words else 1
    
    # Calcular vocab automáticamente
    vocab_size = min(max(1000, unique_words * 2), 30000)
    
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        continuing_subword_prefix="##"
    )
    
    tokenizer.train_from_iterator([text], trainer)
    encoding = tokenizer.encode(text)
    return encoding.tokens, len(encoding.tokens)

# =======================
# 5. TikToken (sin cambios - ya es automático)
# =======================
def tiktoken_tokenizer(text):
    """TikToken - ya optimizado automáticamente"""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    return [enc.decode([t]) for t in tokens], len(tokens)

# =======================
# 6. Hybrid Auto (Estrategia inteligente)
# =======================
def hybrid_auto_tokenizer(text):
    """Tokenizador híbrido que elige la mejor estrategia automáticamente"""
    text_length = len(text)
    unique_chars = len(set(text))
    words = text.split()
    unique_words = len(set(words))
    
    # Decidir estrategia automáticamente
    if text_length < 500:
        # Texto corto: usar word-level simple
        return text.split(), len(text.split())
    elif unique_chars / text_length > 0.4:
        # Texto muy diverso: usar character-level
        return list(text), len(text)
    elif len([w for w in words if len(w) > 10]) > len(words) * 0.3:
        # Muchas palabras largas: usar subword
        return bpe_auto_tokenizer(text)
    else:
        # Caso general: usar SentencePiece
        return sentencepiece_auto(text)

# =======================
# Métodos disponibles
# =======================
methods = {
    "BPE Auto (Hugging Face)": bpe_auto_tokenizer,
    "SentencePiece Auto": sentencepiece_auto,
    "ByteLevel Auto": byte_level_auto,
    "WordPiece Auto": wordpiece_auto,
    "TikToken (OpenAI)": tiktoken_tokenizer,
    "Hybrid Auto": hybrid_auto_tokenizer,
}

def comparar_resultados(results):
    """Función para hacer una comparación completa de todos los tokenizadores"""
    print("\n" + "=" * 80)
    print("🤖 COMPARACIÓN DE TOKENIZADORES AUTOMÁTICOS")
    print("=" * 80)
    
    # Tabla de resumen
    print("\n📊 RESUMEN DE RESULTADOS:")
    print("-" * 70)
    print(f"{'Tokenizador':<25} {'Tokens':<10} {'Eficiencia':<15} {'Automático':<10}")
    print("-" * 70)
    
    min_tokens = min(result['count'] for result in results.values() if result['count'] != float('inf'))
    
    for name, result in results.items():
        if result['count'] == float('inf'):
            efficiency = "❌ Error"
            auto_level = "N/A"
        else:
            efficiency = "🟢 Excelente" if result['count'] == min_tokens else \
                        "🟡 Buena" if result['count'] <= min_tokens * 1.2 else \
                        "🔴 Regular"
            auto_level = "✅ 100%" if "Auto" in name else "🔧 Manual"
        
        print(f"{name:<25} {result['count']:<10} {efficiency:<15} {auto_level}")
    
    print("\n🏆 RANKING POR EFICIENCIA:")
    sorted_results = sorted(
        [(name, result) for name, result in results.items() if result['count'] != float('inf')],
        key=lambda x: x[1]['count']
    )
    
    for i, (name, result) in enumerate(sorted_results, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
        auto_indicator = "🤖" if "Auto" in name else "🔧"
        print(f"{medal} {auto_indicator} {name}: {result['count']} tokens")
    
    print(f"\n📏 REQUISITOS MÍNIMOS PARA TEXTOS:")
    print("-" * 40)
    print("• 🔤 SentencePiece/WordPiece: 100+ caracteres, 15+ palabras")
    print("• ⚡ BPE: 50+ caracteres, 10+ palabras")
    print("• 🔢 ByteLevel: 30+ caracteres, 5+ palabras")
    print("• 🤖 TikToken: Sin requisitos (pre-entrenado)")
    print("• 🎯 Hybrid Auto: 20+ caracteres, 3+ palabras")
    print("\n💡 Para mejores resultados: 200+ caracteres, 30+ palabras, texto diverso")
    

if __name__ == "__main__":
    # Configurar argumentos de línea de comandos
    parser = argparse.ArgumentParser(description='Comparar tokenizadores con parámetros automáticos')
    parser.add_argument('--archivo', '-f', type=str, help='Archivo de texto a tokenizar (opcional)')
    parser.add_argument('--mostrar-tokens', '-t', action='store_true', 
                       help='Mostrar todos los tokens (por defecto solo muestra los primeros 10)')
    
    args = parser.parse_args()
    
    # Cargar texto
    TEXT = cargar_texto(args.archivo)
    
    # Validar requisitos mínimos ANTES de procesar
    print("=" * 60)
    tokenizers_compatibles, stats, tokenizers_incompatibles = validar_texto_minimo(TEXT)
    print("=" * 60)
    
    # Filtrar métodos según compatibilidad
    if tokenizers_incompatibles:
        print(f"\n⚠️  ADVERTENCIA: {len(tokenizers_incompatibles)} tokenizadores no podrán funcionar correctamente")
        print("   Se ejecutarán solo los tokenizadores compatibles\n")
        
        # Ofrecer usar texto mínimo si hay muchos incompatibles
        if len(tokenizers_incompatibles) > len(tokenizers_compatibles):
            respuesta = input("❓ ¿Quieres usar un texto de ejemplo que cumpla todos los requisitos? (s/N): ")
            if respuesta.lower() in ['s', 'si', 'sí', 'y', 'yes']:
                TEXT = generar_texto_minimo()
                print("✅ Usando texto de ejemplo mejorado")
                tokenizers_compatibles, stats, _ = validar_texto_minimo(TEXT)
                print("=" * 60)
    
    methods_filtrados = filtrar_metodos_compatibles(methods, tokenizers_compatibles)
    
    # Análisis automático del texto
    text_stats = {
        'length': len(TEXT),
        'unique_chars': len(set(TEXT)),
        'words': len(TEXT.split()),
        'unique_words': len(set(TEXT.split())),
        'avg_word_length': sum(len(w) for w in TEXT.split()) / len(TEXT.split()) if TEXT.split() else 0
    }
    
    # Mostrar información
    print("🤖 ANÁLISIS AUTOMÁTICO DE TOKENIZADORES")
    print("=" * 50)
    print(f"📄 Texto: {TEXT[:80]}{'...' if len(TEXT) > 80 else ''}")
    print(f"📏 Longitud: {text_stats['length']} caracteres")
    print(f"🔢 Caracteres únicos: {text_stats['unique_chars']}")
    print(f"📝 Palabras: {text_stats['words']} ({text_stats['unique_words']} únicas)")
    print(f"📊 Longitud promedio palabra: {text_stats['avg_word_length']:.1f}")
    print(f"📈 Diversidad: {text_stats['unique_chars']/text_stats['length']:.3f}")
    print(f"🎯 Tokenizadores compatibles: {len(tokenizers_compatibles)}/{len(methods)}")
    
    if args.archivo:
        print(f"📁 Fuente: {args.archivo}")
    else:
        print(f"📁 Fuente: Texto por defecto")
    
    print("=" * 60)
    
    # Ejecutar solo tokenizadores compatibles
    results = {}
    print("🚀 EJECUTANDO TOKENIZADORES COMPATIBLES...")
    print("-" * 40)
    
    for name, fn in methods_filtrados.items():
        try:
            print(f"\n🔄 Procesando: {name}")
            tokens, count = fn(TEXT)
            
            if args.mostrar_tokens:
                print("Tokens completos:", tokens)
            else:
                print("Primeros tokens:", tokens[:10], "..." if len(tokens) > 10 else "")
            
            print(f"✅ Número de tokens: {count}")
            
            results[name] = {
                'tokens': tokens,
                'count': count
            }
        except Exception as e:
            print(f"❌ Error en {name}: {e}")
            results[name] = {
                'tokens': [],
                'count': float('inf')
            }
    
    # Comparar resultados
    comparar_resultados(results)
