import React from 'react';
import { BaseModelsTable, LinksCell, StatusCell } from '../base-models-table';
import { SPEECH_RECOGNITION_MODELS } from './models';

export default function SpeechRecognitionModelsTable(): React.JSX.Element {
  const headers = ['Architecture', 'Models', 'Live Audio Streaming', 'Example HuggingFace Models'];

  const rows = SPEECH_RECOGNITION_MODELS.map(({ architecture, streaming, models }) => (
    <>
      <tr key={architecture}>
        <td rowSpan={models.length}>
          <code>{architecture}</code>
        </td>
        <td>{models[0].name}</td>
        <StatusCell value={streaming} rowSpan={models.length} />
        <LinksCell links={models[0].links} />
      </tr>
      {models.slice(1).map(({ name, links }) => (
        <tr key={name}>
          <td>{name}</td>
          <LinksCell links={links} />
        </tr>
      ))}
    </>
  ));

  return <BaseModelsTable headers={headers} rows={rows} />;
}
