/**
 * Data sources: where the numbers come from. A simulated market (true effects known, so the
 * method can be checked), your own files, or a real public sample. Below, every saved dataset.
 */
import { useSearchParams } from 'react-router'

import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

import { DatasetsTable } from './DatasetsTable'
import { SamplesList } from './SamplesList'
import { SimulateForm } from './SimulateForm'
import { UploadFlow } from './UploadFlow'

type Source = 'simulate' | 'upload' | 'sample'

const SOURCES: { value: Source; label: string; description: string }[] = [
  {
    value: 'simulate',
    label: 'Simulate a market',
    description: 'A market where the true effects are known, so every estimate can be checked against the truth.',
  },
  {
    value: 'upload',
    label: 'Upload your data',
    description: 'Your sales (required), and optionally competitor prices, products and a calendar, as CSV or Excel.',
  },
  {
    value: 'sample',
    label: 'Load a real sample',
    description: 'Public retail data, mapped to the same schema. It has no competitor prices, so that mode is shown.',
  },
]

export default function DataPage() {
  const [params, setParams] = useSearchParams()
  const requested = params.get('source')
  const source: Source = SOURCES.some((s) => s.value === requested) ? (requested as Source) : 'simulate'

  return (
    <PageSheet>
      <PageHeader
        question="Where does the data come from?"
        finding="Simulate a market with known true effects, upload your own sales and competitor prices, or load a real sample. Every page then works on the dataset you pick."
      />
      <div className="border-t border-rule px-8 pt-5 pb-8">
        <Tabs value={source} onValueChange={(value) => setParams({ source: value }, { replace: true })}>
          <TabsList aria-label="Data source">
            {SOURCES.map((s) => (
              <TabsTrigger key={s.value} value={s.value}>
                {s.label}
              </TabsTrigger>
            ))}
          </TabsList>
          {SOURCES.map((s) => (
            <TabsContent key={s.value} value={s.value} className="flex flex-col gap-6 pt-2">
              <p className="max-w-[80ch] text-[13.5px] text-muted-ink">{s.description}</p>
              {s.value === 'simulate' && <SimulateForm />}
              {s.value === 'upload' && <UploadFlow />}
              {s.value === 'sample' && <SamplesList />}
            </TabsContent>
          ))}
        </Tabs>
      </div>
      <Section title="Your datasets" description="Newest first. Open one to explore it; deleting removes its results too.">
        <DatasetsTable />
      </Section>
    </PageSheet>
  )
}
