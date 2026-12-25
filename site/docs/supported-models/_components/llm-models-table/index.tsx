import React from 'react';
import { BaseModelsTable, LinksCell, ModelNameCell } from '../base-models-table';
import { LLM_MODELS } from './models';

export default function LLMModelsTable(): React.JSX.Element {
  const headers = ['Architecture', 'Models', 'Example HuggingFace Models'];

  const rows = LLM_MODELS.map(({ architecture, models }) => (
    <>
      <tr key={architecture}>
        <td rowSpan={models.length}>
          <code>{architecture}</code>
        </td>
        <ModelNameCell {...models[0]} />
        <LinksCell links={models[0].links} />
      </tr>
      {models.slice(1).map((model) => (
        <tr key={model.name}>
          <ModelNameCell {...model} />
          <LinksCell links={model.links} />
        </tr>
      ))}
    </>
  ));

  return <BaseModelsTable headers={headers} rows={rows} />;
}
