"""Coherence module: something printed on the page did not exist on the day of the document.

The texts are made up. "|" separates the rows, three spaces the columns.
"""

import time
from datetime import date

import pytest

from src.modules.coherence.document_day import document_days
from src.modules.coherence.legal_dates import check_ceiling, check_facts, check_vat_rate
from src.modules.coherence.legal_facts import CEILINGS, FACTS, VAT_RATES
from src.modules.coherence.sheet import Sheet
from src.modules.shared.page_rows import normalize


def _sheet(*pages: str) -> Sheet:
    return Sheet(tuple(normalize(page.replace("|", "\n")) for page in pages))


def _found(check, *pages: str) -> tuple[str, str] | None:
    flag = check(_sheet(*pages))
    return flag and (flag.details["kind"], flag.details["found"])


# --- the day of the document --------------------------------------------------------

@pytest.mark.parametrize("text, day", [
    ("Facture n° F-88|Date de facture : 15/10/2026   Échéance : 14/11/2026", date(2026, 10, 15)),
    ("Facture n° F-88 du 3 mars 2017|Livraison le 20/02/2017", date(2017, 3, 3)),
    ("Date   N° de facture   Client|12/05/2009   F-88   C-12", date(2009, 5, 12)),       # the title is above
    ("Rechnungsdatum: 06.10.2026|Fällig am 20.10.2026", date(2026, 10, 6)),
    ("Invoice date: 10/25/2019|Due date: 11/24/2019", date(2019, 10, 25)),               # the month first
    ("Data fattura: 9 ottobre 2007", date(2007, 10, 9)),
    ("Fait à Lyon, le 1er juin 2021|Né le 04/02/1988, entré le 01/09/2015", date(2021, 6, 1)),
    ("Contrat du 12 juin 2014|Fait à Metz, le 5 avr. 24", date(2024, 4, 5)),
    ("Facture G-74   du 30/06/2008", date(2008, 6, 30)),
    ("Lyon, le 5 avril 2017|Madame,", date(2017, 4, 5)),
    ("SCI des Tilleuls   Le 5 avril 2017|Objet : votre bail", date(2017, 4, 5)),
    ("Bulletin de paie|Période du 01/05/2021 au 31/05/2021|Paiement le 28/05/2021", date(2021, 5, 31)),
    ("Bulletin de paie|Période : 05/2026|Début de contrat : 01/09/2019", date(2026, 5, 31)),
    ("Facture du 12/05/99", date(1999, 5, 12)),
    ("Bulletin de salaire|Période : mars 2018|Ancienneté : 02/01/2011", date(2018, 3, 31)),
])
def test_the_day_of_a_document(text, day):
    days = document_days(_sheet(text))
    assert (days.first, days.last) == (day, day)


@pytest.mark.parametrize("text", [
    "Loi informatique et libertés du 6 janvier 1978, vous disposez d'un droit d'accès",
    "Tél. 01 99 00 12 13|SARL créée le 12/03/2004",
    "Le 12/03/2004   ouverture|Le 15/10/2026   fermeture",                                 # which one?
    "Date   Libellé   Montant|28/03/2012   Virement   12,00|05/09/2018   Carte   8,00",   # a list of operations
    "31/02/2020   Dossier",
    "",
])
def test_a_page_that_does_not_say_its_day(text):
    assert document_days(_sheet(text)) is None


# --- VAT rates --------------------------------------------------------------------------

FR = "|SIRET 552 081 317 00012   TVA FR 27 552 081 317"


@pytest.mark.parametrize("text, found", [
    ("Facture du 12/05/2009|TVA 20 %   84,00" + FR, ("not_yet", "TVA 20 %, 12/05/2009")),
    ("Facture du 15/10/2026|TVA (19,6 %)   196,00 €" + FR, ("no_longer", "TVA 19,6 %, 15/10/2026")),
    ("Facture du 15/10/2026|Taux   Base HT   Montant TVA|19,60 %   1 000,00   196,00" + FR, ("no_longer", "TVA 19,60 %, 15/10/2026")),
    ("Rechnungsdatum: 06.10.2026|zzgl. 16 % MwSt.   160,00 €|USt-IdNr. DE 136695976", ("no_longer", "TVA 16 %, 06/10/2026")),
    ("Rechnungsdatum: 06.10.2026|zzgl. 16 % MwSt.   160,00 €", ("no_longer", "TVA 16 %, 06/10/2026")),   # the tax and the euro
    ("Invoice date: 5 April 2024|VAT 17.5%   £ 175.00", ("no_longer", "TVA 17.5 %, 05/04/2024")),
    ("Facture du 15/10/2026|Commande du 12/03/2013|TVA 19,6 %   196,00" + FR, ("no_longer", "TVA 19,6 %, 15/10/2026")),   # not said to be a copy
    ("Rechnungsdatum: 06.10.2019|MWST 8.1 %   81.00|CHE-116.281.710 MWST", ("not_yet", "TVA 8.1 %, 06/10/2019")),
    ("Facture du 15/10/2026|TVA 7 %   70,00|TVA client FR 40 303 265 045" + FR, ("no_longer", "TVA 7 %, 15/10/2026")),   # a sale at home
    ("Facture du 15/10/2026|Taux   Base HT   TVA|18 %   1 665,00   299,70|TVA client FR 40 303 265 045" + FR, ("never", "TVA 18 %, 15/10/2026")),
])
def test_a_rate_of_another_time(text, found):
    assert _found(check_vat_rate, text) == found


@pytest.mark.parametrize("text", [
    "Facture du 12/05/2009|TVA 19,6 %   84,00" + FR,
    "Facture du 12/05/2009|TVA 5,5 %   84,00" + FR,
    "Devis du 20/11/2013|TVA 20 %   84,00" + FR,                                            # announced
    "Facture du 10/02/2015|Solde du chantier|TVA 19,6 %   84,00" + FR,
    "Avoir du 15/10/2026|TVA 19,6 %   84,00" + FR,
    "Facture du 15/10/2026|Rappel facture du 12/03/2013   TVA 19,6 %   84,00" + FR,
    "Facture du 15/10/2026|Passage de la TVA de 19,6 % à 20 %" + FR,                        # charges nothing
    "Rechnungsdatum: 06.10.2020|zzgl. 16 % MwSt.   160,00 €|USt-IdNr. DE 136695976",
    "Facture du 15/10/2026|TVA 21 %   84,00|N° TVA BE 0428.759.497" + FR,                   # a country that is not in the table
    "Facture du 15/10/2026|TVA 18 %   84,00" + FR,                                          # the buyer may be abroad
    "Facture du 15/10/2026|TVA 19,6 %   84,00",                                             # whose tax?
    "Facture n° F-88 - 12/05/2009|TVA 19,6 %   84,00|Imprimé le 15/10/2026" + FR,            # issued again
    "Fecha de factura: 15/10/2026|IVA 16 %   160,00|Capital social de 1 000 000 pesos",      # Mexico, not Germany
    "Fecha de factura: 15/10/2026|IVA 16 %   160,00|Capital social de 143 041 457 pesos",
    "Facture du 15/10/2026|Acompte 25 % (TVA)   1 000,00   250,00|Remise 15 % avant TVA   200,00   30,00|TVA client FR 40 303 265 045" + FR,
    "Facture du 15/10/2026|25 % d'acompte (TVA)   1 000,00   250,00|7 % de remise TVA   200,00   14,00|TVA client FR 40 303 265 045" + FR,
    "Facture du 15/10/2026|Remise 7 % avant TVA   200,00   14,00" + FR,
    "Facture du 12/05/99|TVA 20,6 %   84,00" + FR,
    "Facture du 12/05/2009|TVA 20 %   84,00 €   924,00 MAD",                                # Morocco
    "Factuurdatum: 05-04-2024|BTW 21 %   84,00 €",                                          # Belgium or the Netherlands
    "Data fattura: 09/10/2024|Ritenuta 20 %   IVA 22 %   220,00 €|P. IVA IT 00743110157",
    "Data fattura: 09/10/2024|IVA esclusa, ritenuta 20 %   200,00 €|Ritenuta 20 % (IVA esclusa)   200,00 €",
    # A consumer abroad pays the rate of their own country, the seller prints its own number only
    "Facture du 15/10/2026|TVA 20 %   84,00|P. IVA IT 00743110157",
    "Rechnungsdatum: 06.10.2026|19 % MwSt.   160,00 €|BTW NL 004495445B01",
    "Facture du 15/03/2017|TVA 20 %   84,00|P. IVA IT 00743110157",
    "Remise 7 %   84,00|Facture du 15/10/2026|TVA 20 %   84,00" + FR,
])
def test_an_honest_rate(text):
    assert _found(check_vat_rate, text) is None


# --- names, texts of law, lines ------------------------------------------------------------

SLIP = "Bulletin de paie|Période du 01/{0} au 28/{0}|"
HOME_TAX = "Taxe d'habitation {0}|Référence de l'avis 25 35 4417820 63|Fait à Rennes, le 30/10/{0}|"


@pytest.mark.parametrize("text, found", [
    ("Attestation|Fait à Rennes, le 17/05/2022|France Travail Bretagne", ("not_yet", "France Travail, 17/05/2022")),
    (SLIP.format("05/2021") + "Montant net social   1 912,40", ("not_yet", "montant net social, 28/05/2021")),
    (SLIP.format("03/2018") + "Prélèvement à la source   2 050,00   3,50   71,75", ("not_yet", "prélèvement à la source, 28/03/2018")),
    (SLIP.format("10/2026") + "AGFF   2 640,00   0,80   21,12   1,20   31,68", ("no_longer", "AGFF, 28/10/2026")),
    (SLIP.format("10/2026") + "Assurance chômage   2 640,00   2,40   63,36   4,05   106,92", ("no_longer", "chômage (part salariale), 28/10/2026")),
    (SLIP.format("10/2026") + "Assurance chômage   2 640,00   2,40 %", ("no_longer", "chômage (part salariale), 28/10/2026")),
    ("Attestation|Fait à Rennes, le 17/05/2012|Règlement (UE) 2016/679", ("not_yet", "règlement (UE) 2016/679, 17/05/2012")),
    ("Facture TE-55   du 12 janvier 2019|TotalEnergies vous remercie", ("not_yet", "TotalEnergies, 12/01/2019")),
    ("Relevé de compte du 31/03/2018|BoursoBank", ("not_yet", "BoursoBank, 31/03/2018")),
    ("Facture du 12/05/2014|Gestionnaire du réseau : Enedis", ("not_yet", "Enedis, 12/05/2014")),
    ("Facture du 12/05/2014|Engie   84,00", ("not_yet", "Engie, 12/05/2014")),
    ("Devis du 12/05/2018|Aide MaPrimeRénov'   - 1 200,00", ("not_yet", "MaPrimeRénov', 12/05/2018")),
    ("Attestation|Fait à Rennes, le 17/05/2019|DREETS Bretagne", ("not_yet", "DREETS, 17/05/2019")),
    ("Facture du 12/05/2016|Litiges : tribunal judiciaire de Vannes", ("not_yet", "tribunal judiciaire, 12/05/2016")),
    ("Facture du 12/05/2009|Indemnité forfaitaire de 40 € pour frais de recouvrement", ("not_yet", "indemnité de 40 €, 12/05/2009")),
    (SLIP.format("10/2026") + "Sécurité sociale - maladie   2 870,00   0,75   21,53", ("no_longer", "maladie 0,75 %, 28/10/2026")),
    (HOME_TAX.format(2024) + "Résidence secondaire|Contribution à l'audiovisuel public   138 €", ("no_longer", "audiovisuel public, 30/10/2024")),
    (HOME_TAX.format(2025) + "Résidence principale - 14 chemin des Dunes", ("no_longer", "taxe d'habitation (résidence principale), 30/10/2025")),
    ("Relevé de compte du 31/10/2026|Garantie des dépôts : 70 000 €", ("no_longer", "garantie des dépôts de 70 000 €, 31/10/2026")),
    ("Facture du 12/05/2012|Pénalités : art. L.441-10 du code de commerce", ("not_yet", "art. L441-10, 12/05/2012")),
])
def test_a_thing_of_another_time(text, found):
    assert _found(check_facts, text) == found


@pytest.mark.parametrize("text", [
    "Attestation|Fait à Rennes, le 17/05/2024|France Travail Bretagne",
    "Contrat|Fait à Rennes, le 17/05/2022|Agence France Travail Temporaire",
    "Attestation|Fait à Rennes, le 17/05/2022|France Travail|Duplicata imprimé le 02/02/2025",   # issued again
    "Attestation|Fait à Rennes, le 17/05/2022|France Travail|Modèle 2024",
    SLIP.format("10/2026") + "Assurance chômage   2 640,00         4,05   106,92",                 # the employer only
    SLIP.format("10/2026") + "Technicien du spectacle|Assurance chômage   2 640,00   2,40   63,36   9,05   238,92",
    SLIP.format("10/2026") + "SAM Riviera, Monaco|AGFF   2 640,00   0,80   21,12",
    "Contrat signé le 12 juin 2014|Attestation destinée à France Travail|Fait à Metz, le 5 avr. 24",
    "BoursoBank|Né à Brest, le 3 mars 2001",                                                       # the day of an event
    "Marathon de Vannes, le 3 mars 2001|Partenaire : Engie",
    "Nantes, 14 mars 2013 : réunion de lancement|Depuis, Engie a repris le dossier",
    "Attestation de paiement|Facture TE-55   du 12 janvier 2019|TotalEnergies vous remercie",      # the invoice, not the attestation
    "Facture 12   du 5 janvier 2013|Facture 14   du 5 mars 2013|Engie",
    SLIP.format("10/2026") + "SARL Condamine, MC 98000|Assurance chômage   2 640,00   2,40 %   63,36",
    SLIP.format("10/2026") + "Chômage, régul. 2016   2 640,00   2,40 %   63,36",
    SLIP.format("10/2026") + "Cotisation spéciale chômage   2,40",
    SLIP.format("05/2026") + "Jours maladie   0,75|Absence maladie   0,75   15,00   11,25",
    "Bulletin de paie|Édité le 12/03/2026|AGFF   2 640,00   0,80   21,12   1,20   31,68",          # of which month?
    "Bail|Fait à Rennes, le 17/05/2026|Résidence principale du locataire|Le locataire acquitte la taxe d'habitation",
    HOME_TAX.format(2025) + "Résidence secondaire|Résidence principale - 5 rue des Cerisiers",
    "Facture du 12/05/2009|Indemnité forfaitaire de déplacement   40,00 €",
    "Facture du 12/05/2009|Frais de recouvrement   40,00 €",                                       # of the contract
    "SOS France Travail Services|Fait à Rennes, le 17/05/2011",                                    # a company
    "Facture n° 2016/679|Date : 12/02/2016|Dossier 2016/679, règlement à 30 jours",
    "BoursoBank|Date d'ouverture du compte   04/04/2012",                                          # today's letterhead
    "Engie, vos relevés|04/04/2013   1520",
    SLIP.format("10/2026") + "Les cotisations AGFF ont été remplacées en 2019",
    "Relevé de compte du 31/10/2026|Garantie des titres : 70 000 €. Garantie des dépôts : 100 000 €",
    "Facture du 12/05/2009|Engin de chantier   84,00",
])
def test_an_honest_page(text):
    assert _found(check_facts, text) is None


@pytest.mark.parametrize("month, ceiling, found", [
    ("06/2026", "3 864,00", ("ceiling", "3 864,00, 28/06/2026")), ("06/2026", "4 005,00", None), ("01/2026", "3 925,00", None),
    ("06/2026", "3 100,00", None),                                                                    # part of the month
])
def test_the_ceiling_of_another_year(month, ceiling, found):
    text = SLIP.format(month) + f"Salaire brut   4 900,00|Vieillesse plafonnée   {ceiling}   6,90   266,62"
    assert _found(check_ceiling, text) == found


def test_the_ceiling_needs_the_month_of_the_slip():
    row = "|Plafond SS du mois   4 005,00"
    assert _found(check_ceiling, "Bulletin de paie|Période : 05/2026|Début de contrat : 01/09/2019" + row) is None
    assert _found(check_ceiling, "Bulletin de paie|Convention collective   15/12/1987" + row) is None
    assert _found(check_ceiling, "Bulletin de paie|MAI 2026|Rappel salaire 03/2023   150,00|Mois d'entrée : 09/2019" + row) is None


@pytest.mark.parametrize("month, row, found", [
    ("08/2023", "Plafond SS du mois   3 311,00", ("ceiling", "3 311,00, 28/08/2023")), ("08/2023", "Plafond SS du mois   3 666,00", None),
    ("08/2023", "Plafond SS du mois   1 833,00", None), ("08/2023", "Mayotte|Plafond SS du mois   3 311,00", None),
    ("06/2027", "Plafond mensuel   4 005,00", None), ("06/2027", "Plafond mensuel   3 311,00", ("ceiling", "3 311,00, 28/06/2027")),   # 2027 is not known
])
def test_the_ceiling_printed_on_the_slip(month, row, found):
    assert _found(check_ceiling, SLIP.format(month) + row) == found


# --- the table ---------------------------------------------------------------------------------

def test_the_periods_of_a_rate_do_not_overlap():
    for rates in VAT_RATES.values():
        for one in rates:
            assert one.first < one.last
            assert not any(two is not one and two.percent == one.percent and one.first <= two.last and two.first <= one.last for two in rates)


def test_every_fact_has_a_limit():
    assert all((fact.first.year > 1900) != (fact.last.year < 2200) for fact in FACTS)


def test_the_ceiling_of_this_year_is_known():
    """Published each December: add the next one to legal_facts.CEILINGS."""
    assert max(CEILINGS) >= 2026 and sorted(CEILINGS) == list(range(min(CEILINGS), max(CEILINGS) + 1))


@pytest.mark.parametrize("page", [
    "12/12/2020 " * 90 + "|", "9" * 1000 + "|", "tva 20 % " * 110 + "|", "janvier " * 120 + "|", "fr 12 345 678 901 " * 50 + "|", "le " * 330 + "|",
    "cif " * 250 + "|", "tva 18 %   100,00   18,00|", "indemnite forfaitaire 40 " * 40 + "|", "2 640,00   0,75   maladie " * 38 + "|",
    "chomage   " + "1,00   " * 140 + "|",
])
def test_hostile_pages_are_read_fast(page):
    sheet, start = _sheet(f"Bulletin de paie|Facture du 12/05/2009{FR}|" + page * 200), time.monotonic()
    for check in (check_vat_rate, check_facts, check_ceiling):
        check(sheet)
    assert time.monotonic() - start < 3
