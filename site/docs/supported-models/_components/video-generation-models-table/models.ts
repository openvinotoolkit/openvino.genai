type VideoGenerationModelType = {
  architecture: string;
  textToVideo: boolean;
  imageToVideo: boolean;
  loraSupport: boolean;
  links: string[];
  notesLink?: string;
};

export const VIDEO_GENERATION_MODELS: VideoGenerationModelType[] = [
  {
    architecture: 'LTX-Video',
    textToVideo: true,
    imageToVideo: true,
    loraSupport: true,
    links: ['https://huggingface.co/Lightricks/LTX-Video', 'https://huggingface.co/Lightricks/LTX-Video-0.9.5'],
    notesLink: '#ltx-video-notes',
  },
  {
    architecture: 'LTX-2',
    textToVideo: true,
    imageToVideo: false,
    loraSupport: false,
    links: ['https://huggingface.co/Lightricks/LTX-2'],
  },
  {
    architecture: 'LTX-2.3',
    textToVideo: true,
    imageToVideo: false,
    loraSupport: false,
    links: ['https://huggingface.co/diffusers/LTX-2.3-Diffusers'],
  },
  {
    architecture: 'Wan2.2',
    textToVideo: true,
    imageToVideo: false,
    loraSupport: false,
    links: ['https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers'],
  },
];
