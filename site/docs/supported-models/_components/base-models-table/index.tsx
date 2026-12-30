import Link from '@docusaurus/Link';
import { Children } from 'react';

type BaseModelsTableProps = {
  headers: string[];
  rows: React.JSX.Element[];
};

export function BaseModelsTable({ headers, rows }: BaseModelsTableProps): React.JSX.Element {
  return (
    <table>
      <thead>
        <tr>
          {headers.map((v) => (
            <th key={v}>{v}</th>
          ))}
        </tr>
      </thead>
      <tbody style={{ verticalAlign: 'baseline' }}>{Children.map(rows, (row) => row)}</tbody>
    </table>
  );
}

export const LinksCell = ({ links }: { links: string[] }) => (
  <td>
    <ul>
      {links.map((link) => (
        <li key={link}>
          <Link href={link}>{new URL(link).pathname.slice(1)}</Link>
        </li>
      ))}
    </ul>
  </td>
);

export const StatusCell = ({ value, rowSpan }: { value: boolean; rowSpan?: number }) => (
  <td style={{ textAlign: 'center' }} rowSpan={rowSpan}>
    {value ? '✅' : '❌'}
  </td>
);

const GENAI_CLI_GUIDE = '/docs/guides/model-preparation/convert-to-openvino#genai-cli';

export type ModelNameCellProps = {
  name: string;
  notesLink?: string;
  // The model is converted by genai-cli only, optimum-cli does not support it yet.
  genaiCliOnly?: boolean;
};

export const ModelNameCell = ({ name, notesLink, genaiCliOnly }: ModelNameCellProps) => (
  <td>
    {name}
    {notesLink && (
      <>
        &nbsp;(<Link href={notesLink}>Notes</Link>)
      </>
    )}
    {genaiCliOnly && (
      <>
        &nbsp;(<Link href={GENAI_CLI_GUIDE}>genai-cli only</Link>)
      </>
    )}
  </td>
);
