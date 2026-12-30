export type VLMModel = {
  name: string;
  links: string[];
  notesLink?: string;
  // The model is converted by genai-cli only, optimum-cli does not support it yet.
  genaiCliOnly?: boolean;
};

type VLMModelType = {
  architecture: string;
  models: VLMModel[];
};

export const VLM_MODELS: VLMModelType[] = [
  {
    architecture: 'Bagel',
    models: [
      {
        name: 'BAGEL-7B-MoT',
        links: ['https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT'],
        notesLink: '#bagel-notes',
      },
    ],
  },
  {
    architecture: 'InternVLChat',
    models: [
      {
        name: 'InternVLChatModel',
        links: [
          'https://huggingface.co/OpenGVLab/InternVL2-1B',
          'https://huggingface.co/OpenGVLab/InternVL2-2B',
          'https://huggingface.co/OpenGVLab/InternVL2-4B',
          'https://huggingface.co/OpenGVLab/InternVL2-8B',
          'https://huggingface.co/OpenGVLab/InternVL2_5-1B',
          'https://huggingface.co/OpenGVLab/InternVL2_5-2B',
          'https://huggingface.co/OpenGVLab/InternVL2_5-4B',
          'https://huggingface.co/OpenGVLab/InternVL2_5-8B',
          'https://huggingface.co/OpenGVLab/InternVL3-1B',
          'https://huggingface.co/OpenGVLab/InternVL3-2B',
          'https://huggingface.co/OpenGVLab/InternVL3-8B',
          'https://huggingface.co/OpenGVLab/InternVL3-9B',
          'https://huggingface.co/OpenGVLab/InternVL3-14B',
          'https://huggingface.co/OpenGVLab/InternVL3_5-1B',
        ],
        notesLink: '#internvl2-notes',
      },
    ],
  },
  {
    architecture: 'LFM3VL',
    models: [
      {
        name: 'LFM3-VL',
        links: ['https://huggingface.co/LiquidAI/LFM3-VL-2B'],
        notesLink: '#lfm3-vl-notes',
      },
    ],
  },
  {
    architecture: 'LFM3Omni',
    models: [
      {
        name: 'LFM3-Omni',
        links: ['https://huggingface.co/LiquidAI/LFM3-Omni-2B'],
        notesLink: '#lfm3-omni-notes',
      },
    ],
  },
  {
    architecture: 'LLaVA',
    models: [
      {
        name: 'LLaVA-v1.5',
        links: ['https://huggingface.co/llava-hf/llava-1.5-7b-hf'],
      },
    ],
  },
  {
    architecture: 'nanoLLaVA',
    models: [
      {
        name: 'nanoLLaVA',
        links: ['https://huggingface.co/qnguyen3/nanoLLaVA'],
        notesLink: '#nanollava-notes',
      },
      {
        name: 'nanoLLaVA-1.5',
        links: ['https://huggingface.co/qnguyen3/nanoLLaVA-1.5'],
      },
    ],
  },
  {
    architecture: 'LLaVA-NeXT',
    models: [
      {
        name: 'LLaVA-v1.6',
        links: [
          'https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf',
          'https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf',
          'https://huggingface.co/llava-hf/llama3-llava-next-8b-hf',
        ],
      },
    ],
  },
  {
    architecture: 'LLaVA-NeXT-Video',
    models: [
      {
        name: 'LLaVA-Next-Video',
        links: [
          'https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf',
        ],
      },
    ],
  },
  {
    architecture: 'VideoChat-Flash',
    models: [
      {
        name: 'videochat_flash_qwen',
        links: [
          'https://modelscope.cn/OpenGVLab/VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B',
        ],
        notesLink: '#videochat-flash-notes',
      },
    ],
  },
  {
    architecture: 'MiniCPMO',
    models: [
      {
        name: 'MiniCPM-o-2_6',
        links: ['https://huggingface.co/openbmb/MiniCPM-o-2_6'],
        notesLink: '#minicpm-o-notes',
      },
    ],
  },
  {
    architecture: 'MiniCPMV',
    models: [
      {
        name: 'MiniCPM-V-2_6',
        links: ['https://huggingface.co/openbmb/MiniCPM-V-2_6'],
      },
      {
        name: 'MiniCPM-V-4_5',
        links: ['https://huggingface.co/openbmb/MiniCPM-V-4_5'],
        notesLink: '#minicpm-v-4_5-notes',
      },
    ],
  },
  {
    architecture: 'MiniCPMV4_7',
    models: [
      {
        name: 'MiniCPM-V-4.7',
        links: [
          'https://huggingface.co/openbmb/MiniCPM-V-4.7-1B',
          'https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B',
        ],
        notesLink: '#minicpmv4_7-notes',
      },
    ],
  },
  {
    architecture: 'MiniCPMOcrForConditionalGeneration',
    models: [
      {
        name: 'MiniCPM-OCR-1.0',
        links: ['https://huggingface.co/openbmb/MiniCPM-OCR-1.0'],
      },
    ],
  },
  {
    architecture: 'MiniCPMV4_6ForConditionalGeneration',
    models: [
      {
        name: 'MiniCPM-V-4.6',
        links: ['https://huggingface.co/openbmb/MiniCPM-V-4.6'],
        notesLink: '#minicpmv4_6-notes',
      },
    ],
  },
  {
    architecture: 'Molmo2ForConditionalGeneration',
    models: [
      {
        name: 'Molmo2',
        links: ['https://huggingface.co/allenai/MolmoWeb-4B'],
        notesLink: '#molmo2-notes',
        genaiCliOnly: true,
      },
    ],
  },
  {
    architecture: 'MuseGlimmerForConditionalGeneration',
    models: [
      {
        name: 'Muse-Glimmer',
        links: ['https://huggingface.co/meta-models/Muse-Glimmer-30B'],
      },
    ],
  },
  {
    architecture: 'Mistral3ForConditionalGeneration',
    models: [
      {
        name: 'Mistral3',
        links: [
          'https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512',
          'https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512',
        ],
        notesLink: '#mistral3-notes',
      },
    ],
  },
  {
    architecture: 'Phi3VForCausalLM',
    models: [
      {
        name: 'phi3_v',
        links: [
          'https://huggingface.co/microsoft/Phi-3-vision-128k-instruct',
          'https://huggingface.co/microsoft/Phi-3.5-vision-instruct',
        ],
        notesLink: '#phi3_v-notes',
      },
    ],
  },
  {
    architecture: 'Phi4MMForCausalLM',
    models: [
      {
        name: 'phi4mm',
        links: [
          'https://huggingface.co/microsoft/Phi-4-multimodal-instruct',
        ],
        notesLink: '#phi4mm-notes'
      },
    ],
  },
  {
    architecture: 'Qwen2-VL',
    models: [
      {
        name: 'Qwen2-VL',
        links: [
          'https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct',
          'https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct',
          'https://huggingface.co/Qwen/Qwen2-VL-2B',
          'https://huggingface.co/Qwen/Qwen2-VL-7B',
        ],
      },
    ],
  },
  {
    architecture: 'Qwen2.5-VL',
    models: [
      {
        name: 'Qwen2.5-VL',
        links: [
          'https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct',
          'https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct',
        ],
      },
      {
        name: 'Fara-7B',
        links: [
          'https://huggingface.co/microsoft/Fara-7B',
        ],
      },
    ],
  },
  {
    architecture: 'Qwen3-VL',
    models: [
      {
        name: 'Qwen3-VL',
        links: [
          'https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct',
          'https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking',
          'https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct',
          'https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking',
          'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct',
          'https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking',
          'https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct',
          'https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking',
        ],
        notesLink: '#qwen3_vl-notes',
      },
    ],
  },
  {
    architecture: 'Qwen3.5',
    models: [
      {
        name: 'Qwen3.5',
        links: [
          'https://huggingface.co/Qwen/Qwen3.5-0.8B',
          'https://huggingface.co/Qwen/Qwen3.5-2B',
          'https://huggingface.co/Qwen/Qwen3.5-4B',
          'https://huggingface.co/Qwen/Qwen3.5-9B',
          'https://huggingface.co/Qwen/Qwen3.5-27B',
          'https://huggingface.co/Qwen/Qwen3.5-35B-A3B',
        ],
        notesLink: '#qwen3_5-notes',
      },
      {
        name: 'Qwen3.6',
        links: [
          'https://huggingface.co/Qwen/Qwen3.6-27B',
          'https://huggingface.co/Qwen/Qwen3.6-35B-A3B',
        ],
        notesLink: '#qwen3_5-notes',
      },
      {
        name: 'Qwen3.8',
        links: [
          'https://huggingface.co/Qwen/Qwen3.8-27B',
        ],
        notesLink: '#qwen3_5-notes',
      },
    ],
  },
  {
    architecture: 'Qwen4',
    models: [
      {
        name: 'Qwen4-35B-A3B',
        links: [
          'https://huggingface.co/Qwen/Qwen4-35B-A3B',
        ],
        notesLink: '#qwen4-notes',
      },
    ],
  },
  {
    architecture: 'DeepseekOCR2ForCausalLM',
    models: [
      {
        name: 'DeepSeek-OCR-2',
        links: ['https://huggingface.co/deepseek-community/DeepSeek-OCR-2'],
        notesLink: '#deepseek-ocr-2-notes',
      },
    ],
  },
  {
    architecture: 'Gemma3ForConditionalGeneration',
    models: [
      {
        name: 'gemma3',
        links: [
          'https://huggingface.co/google/gemma-3-4b-it',
          'https://huggingface.co/google/gemma-3-12b-it',
          'https://huggingface.co/google/gemma-3-27b-it',
        ],
      },
    ],
  },
  {
    architecture: 'Gemma3nForConditionalGeneration',
    models: [
      {
        name: 'gemma3n',
        links: [
          'https://huggingface.co/google/gemma-3n-E2B-it',
          'https://huggingface.co/google/gemma-3n-E4B-it',
        ],
      },
    ],
  },
  {
    architecture: 'Gemma4ForConditionalGeneration',
    models: [
      {
        name: 'gemma4',
        links: [
          'https://huggingface.co/google/gemma-4-E2B-it',
          'https://huggingface.co/google/gemma-4-E4B-it',
          'https://huggingface.co/google/gemma-4-26B-A4B-it',
          'https://huggingface.co/google/gemma-4-31B-it',
        ],
        notesLink: '#gemma4-notes',
      },
    ],
  },
  {
    architecture: 'Gemma4UnifiedForConditionalGeneration',
    models: [
      {
        name: 'gemma4_unified',
        links: [
          'https://huggingface.co/google/gemma-4-12B-it',
        ],
        notesLink: '#gemma4-notes',
      },
    ],
  },
];
