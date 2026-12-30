import React from 'react';
import { Navbar } from '@/components/Navbar';
import { useLanguage } from '@/utils/languageContext';

const Terms = () => {
    const { t } = useLanguage();

    return (
        <div className="min-h-screen bg-background">
            <Navbar />
            <main className="page-container pt-32">
                <div className="mb-10 text-center">
                    <h1 className="section-title">{t('termsTitle')}</h1>
                    <p className="section-subtitle">{t('termsSubtitle')}</p>
                </div>

                <div className="prose prose-lg dark:prose-invert max-w-4xl mx-auto">
                    <div className="mb-8 p-8 bg-card rounded-lg shadow-md">
                        <p className="text-sm text-muted-foreground text-right mb-6">{t('termsLastUpdated')}</p>

                        <div className="mb-8">
                            <p className="mb-6">{t('termsIntro')}</p>
                        </div>

                        {/* Section 1: Definitions */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection1Title')}</h2>
                            <div className="overflow-x-auto">
                                <table className="w-full border-collapse">
                                    <thead>
                                        <tr className="bg-accent">
                                            <th className="p-3 text-left">{t('termsSectionTerm')}</th>
                                            <th className="p-3 text-left">{t('termsSectionMeaning')}</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        <tr className="border-b border-muted">
                                            <td className="p-3 font-medium">{t('termsDefAccount')}</td>
                                            <td className="p-3">{t('termsDefAccountMeaning')}</td>
                                        </tr>
                                        <tr className="border-b border-muted">
                                            <td className="p-3 font-medium">{t('termsDefUser')}</td>
                                            <td className="p-3">{t('termsDefUserMeaning')}</td>
                                        </tr>
                                        <tr className="border-b border-muted">
                                            <td className="p-3 font-medium">{t('termsDefContent')}</td>
                                            <td className="p-3">{t('termsDefContentMeaning')}</td>
                                        </tr>
                                        <tr className="border-b border-muted">
                                            <td className="p-3 font-medium">{t('termsDefOutput')}</td>
                                            <td className="p-3">{t('termsDefOutputMeaning')}</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3 font-medium">{t('termsDefSubscription')}</td>
                                            <td className="p-3">{t('termsDefSubscriptionMeaning')}</td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </section>

                        {/* Section 2: Eligibility */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection2Title')}</h2>
                            <p className="mb-4">{t('termsSection2Para1')}</p>
                            <ul className="list-disc pl-6 mb-4">
                                <li className="mb-2">{t('termsSection2Point1')}</li>
                                <li className="mb-2">{t('termsSection2Point2')}</li>
                            </ul>
                            <p>{t('termsSection2Para2')}</p>
                        </section>

                        {/* Section 3: Scope of Service */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection3Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection3Functionality')}</h3>
                            <p className="mb-4">{t('termsSection3FunctionalityText')}</p>
                            <ul className="list-disc pl-6 mb-4">
                                <li className="mb-2">{t('termsSection3Point1')}</li>
                                <li className="mb-2">{t('termsSection3Point2')}</li>
                            </ul>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection3Beta')}</h3>
                            <p className="mb-4">{t('termsSection3BetaText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection3Integrations')}</h3>
                            <p>{t('termsSection3IntegrationsText')}</p>
                        </section>

                        {/* Section 4: Subscription */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection4Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection4Plans')}</h3>
                            <p className="mb-4">{t('termsSection4PlansText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection4Invoicing')}</h3>
                            <p className="mb-4">{t('termsSection4InvoicingText')}</p>
                            <ul className="list-disc pl-6 mb-4">
                                <li className="mb-2">{t('termsSection4InvoicePoint1')}</li>
                                <li className="mb-2">{t('termsSection4InvoicePoint2')}</li>
                            </ul>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection4Taxes')}</h3>
                            <p>{t('termsSection4TaxesText')}</p>
                        </section>

                        {/* Section 5: Use Rights */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection5Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection5License')}</h3>
                            <p className="mb-4">{t('termsSection5LicenseText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection5Prohibited')}</h3>
                            <p className="mb-4">{t('termsSection5ProhibitedText')}</p>
                            <ul className="list-disc pl-6 mb-4">
                                <li className="mb-2">{t('termsSection5ProhibitedPoint1')}</li>
                                <li className="mb-2">{t('termsSection5ProhibitedPoint2')}</li>
                                <li className="mb-2">{t('termsSection5ProhibitedPoint3')}</li>
                                <li className="mb-2">{t('termsSection5ProhibitedPoint4')}</li>
                            </ul>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection5Obligations')}</h3>
                            <p className="mb-4">{t('termsSection5ObligationsText')}</p>
                            <ul className="list-disc pl-6 mb-4">
                                <li className="mb-2">{t('termsSection5ObligationsPoint1')}</li>
                                <li className="mb-2">{t('termsSection5ObligationsPoint2')}</li>
                                <li className="mb-2">{t('termsSection5ObligationsPoint3')}</li>
                            </ul>
                        </section>

                        {/* Sections 6-16 */}
                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection6Title')}</h2>
                            <p className="mb-2">{t('termsSection6Para1')}</p>
                            <p className="mb-2">{t('termsSection6Para2')}</p>
                            <p>{t('termsSection6Para3')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection7Title')}</h2>
                            <p className="mb-4">{t('termsSection7Para1')}</p>
                            <p className="mb-4">{t('termsSection7Para2')}</p>
                            <p>{t('termsSection7Para3')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection8Title')}</h2>
                            <p className="mb-2">{t('termsSection8Para1')}</p>
                            <p className="mb-2">{t('termsSection8Para2')}</p>
                            <p>{t('termsSection8Para3')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection9Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection9Advice')}</h3>
                            <p className="mb-4">{t('termsSection9AdviceText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection9AsIs')}</h3>
                            <p className="mb-4">{t('termsSection9AsIsText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection9Accuracy')}</h3>
                            <p>{t('termsSection9AccuracyText')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection10Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection10Commitment')}</h3>
                            <p className="mb-4">{t('termsSection10CommitmentText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection10Remedy')}</h3>
                            <p>{t('termsSection10RemedyText')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection11Title')}</h2>
                            <p className="mb-4">{t('termsSection11Para1')}</p>
                            <p className="mb-4">{t('termsSection11Para2')}</p>
                            <p>{t('termsSection11Para3')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection12Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection12Term')}</h3>
                            <p className="mb-4">{t('termsSection12TermText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection12Termination')}</h3>
                            <p className="mb-4">{t('termsSection12TerminationText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection12Effect')}</h3>
                            <p>{t('termsSection12EffectText')}</p>
                            <ul className="list-disc pl-6">
                                <li className="mb-2">{t('termsSection12EffectPoint1')}</li>
                                <li className="mb-2">{t('termsSection12EffectPoint2')}</li>
                                <li>{t('termsSection12EffectPoint3')}</li>
                            </ul>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection13Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection13Customer')}</h3>
                            <p className="mb-4">{t('termsSection13CustomerText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection13Company')}</h3>
                            <p className="mb-4">{t('termsSection13CompanyText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection13Exclusions')}</h3>
                            <p>{t('termsSection13ExclusionsText')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection14Title')}</h2>
                            <p>{t('termsSection14Text')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection15Title')}</h2>
                            <p>{t('termsSection15Text')}</p>
                        </section>

                        <section className="mb-8">
                            <h2 className="text-xl font-bold mb-4">{t('termsSection16Title')}</h2>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection16Law')}</h3>
                            <p className="mb-4">{t('termsSection16LawText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection16Resolution')}</h3>
                            <p className="mb-4">{t('termsSection16ResolutionText')}</p>
                            <h3 className="text-lg font-semibold mb-2">{t('termsSection16Arbitration')}</h3>
                            <p>{t('termsSection16ArbitrationText')}</p>
                        </section>
                    </div>

                    <div className="mt-10 mb-8 text-center">
                        <p className="text-muted-foreground">{t('termsContact')}</p>
                    </div>
                </div>
            </main>
        </div>
    );
};

export default Terms;

