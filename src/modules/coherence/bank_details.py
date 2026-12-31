"""Bank details: the same account is printed several times, all must agree."""

import re

from src.models import Flag
from src.modules.coherence.sheet import Sheet, placeholder
from src.modules.shared.iban import validate_iban_checksum
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_BANK_DETAILS"

_NEAR = 150                     # characters between an IBAN and its BIC
# The page has two parties, or two banks: one account each
_TWO_ACCOUNTS = re.compile(r"\b(?:creancier|debiteur|mandat|donneur d'ordre|beneficiaire|2e compte|second compte|autre compte|sequestre)\b")
# A direct debit: the RIB is the customer's account, the IBAN may be the issuer's.
# Not "prelevement" alone: payslips (tax) and bank statements (operations) print it.
_DIRECT_DEBIT = re.compile(r"\b(?:(?:sera|seront|est) preleve|preleve\w* (?:automatiquement )?sur\b"
                           r"|prelevement (?:sepa )?(?:automatique|sur)\b|(?:reglement|paiement) ?:? (?:par )?prelevement"
                           r"|compte (?:a debiter|preleve))")
_OTHER_BANK = re.compile(r"\b(?:intermediaire|correspondant|intermediary|correspondent)\b")

_FR_IBAN = re.compile(r"\bfr\d{2}(?: ?[0-9a-z]{4}){5} ?[0-9a-z]{3}\b")
# A masked account, up to its bank: "fr76 3000 4*** ****"
_MASKED = re.compile(r"\bfr\d{2} ?((?:\d ?){4}[\dx*•#])(?: ?\d){0,18} ?[x*•#]{2}")
# Somebody else's account may be meant, even when its IBAN is not printed
_ANOTHER_ACCOUNT = re.compile(rf"(?<![a-z])[x*•#]{{3}}|\bvotre (?:banque|compte|iban|rib)\b|\b(?:factor|affactur|subrog)"
                              rf"|{_TWO_ACCOUNTS.pattern}|{_DIRECT_DEBIT.pattern}")
_FR_BIC = re.compile(r"\b(?:bic|swift)\b[^a-z0-9]{0,5}(?:code )?(?:swift\W{0,3})?([a-z]{4}fr[a-z0-9]{2}(?:[a-z0-9]{3})?)\b")
# Bank, branch, account and key, in that order, a few words apart at most
_RIB = re.compile(r"(?<!\d)(\d{5})\D{1,40}?(\d{5})\D{1,40}?([0-9a-z]{11})\D{1,40}?(\d{2})(?!\d)")
_RIB_ROW = re.compile(r"(\d{5}) +(\d{5}) +([0-9a-z]{11}) +(\d{2})(?!\d)")
_KEY = re.compile(r"\bcle\b")

# National banks: the first digits of the account name the bank, so does the BIC.
# Every code of each, from the registry of the schwifty library (2026-12). The
# regional banks (Crédit Agricole, Caisse d'Epargne) have dozens.
_CODES: dict[str, set[str]] = {
    "bnpa": {"30004", "11498", "41329"}, "soge": {"30003"}, "crly": {"30002"},
    "psst": {"20041", "10011", "18873"}, "bous": {"40618"}, "bred": {"10107"},
}
_BANKS: dict[str, str] = {code: bic for bic, codes in _CODES.items() for code in codes} | {"10278": "cmci"}
_KNOWN_BICS = frozenset({*_BANKS.values(), "agri"})

# The fifth and sixth letters of a BIC are its country: "COBADEFFXXX".
# Countries of the euro payments area only: "identifiant" also has eleven letters.
_COUNTRIES = ("ad at be bg ch cy cz de dk ee es fi fo fr gb gf gg gi gl gp gr hr hu ie im is it je li lt lu lv mc md me mf mk "
              "mq mt nc nl no pf pl pm pt re ro rs se si sk sm va wf yt").split()
_ANY_IBAN = re.compile(r"\biban\b\W{0,5}([a-z]{2})\d{2}(?= ?[0-9a-z]{4} ?[0-9a-z]{4})")
_ANY_BIC = re.compile(r"\b(?:bic|swift)\b[^a-z0-9\n]{0,5}(?:swift\W{0,3})?([a-z]{4}(" + "|".join(_COUNTRIES) + r")[a-z0-9]{2}(?:[a-z0-9]{3})?)\b")
# A bank of one may hold an account of the other
_SAME_BANKS = ({"fr", "mc", "gp", "mq", "gf", "re", "pm", "yt", "nc", "pf", "wf", "mf"},
               {"gb", "gg", "je", "im"}, {"it", "sm", "va"}, {"ch", "li"}, {"dk", "gl", "fo"})

# RIB key: letters count as digits (a=1 ... i=9, j=1 ...)
_LETTER_DIGITS = str.maketrans("abcdefghijklmnopqrstuvwxyz", "12345678912345678923456789")


def rib_key(bank: str, branch: str, account: str) -> int:
    """The two-digit key of a French account.

    Example:
        >>> rib_key("30006", "00001", "12345678901")
        89
    """
    number = int(account.translate(_LETTER_DIGITS))
    return 97 - (89 * int(bank) + 15 * int(branch) + 3 * number) % 97


def _ibans(text: str) -> list[str]:
    """French IBANs of the text whose check digits are right, without spaces."""
    found = ("".join(match[0].split()) for match in _FR_IBAN.finditer(text))
    return [iban for iban in found if validate_iban_checksum(iban.upper())]


def _next_to_each_other(ibans: list[re.Match], bics: list[re.Match]) -> bool:
    """One of the first IBANs and one of the first BICs are a few words apart."""
    return any(-_NEAR <= bic.start() - iban.end() <= _NEAR or 0 <= iban.start() - bic.end() <= _NEAR
               for bic in bics[:20] for iban in ibans[:20])


def check_rib(sheet: Sheet) -> Flag | None:
    """The account printed as bank, branch, number and key is the one of the IBAN.

    Example:
        "IBAN : FR03 3000 4028 ..." above "Banque 30006 - Guichet 00001 - ..."
        -> Flag(kind="rib_iban")
    """
    ibans = _ibans(sheet.flat)
    if not ibans or _TWO_ACCOUNTS.search(sheet.flat) or _DIRECT_DEBIT.search(sheet.flat):
        return None
    for bank, branch, account, key in _RIB.findall(_FR_IBAN.sub(" ", sheet.flat)):
        if sum(map(str.isdigit, account)) < 5 or rib_key(bank, branch, account) != int(key):
            continue                            # four numbers in a row, or a word: not an account
        if not any(iban[4:] == bank + branch + account + key for iban in ibans):
            return finding(CODE, "rib_iban", f"{bank} {branch} {account} {key}".upper(), sheet.page_of(account))
    return None


def check_rib_key(sheet: Sheet) -> Flag | None:
    """The key printed under "Clé RIB" does not follow from the bank, the branch and the account.

    Example:
        "Code banque  Code guichet  Numéro de compte  Clé RIB", then
        "30006  00001  12345678901  17" (the key is 89) -> Flag(kind="rib_key")
    """
    for index, page in enumerate(sheet.pages):
        rows = page.splitlines()
        for title, row in zip(rows, rows[1:]):
            found = _RIB_ROW.match(row)
            if found and "guichet" in title and _KEY.search(title) and "xx" not in found[3] and not placeholder(found[3]) \
                    and rib_key(found[1], found[2], found[3]) != int(found[4]):
                return finding(CODE, "rib_key", " ".join(found.groups()).upper(), index)
    return None


def _is_of_another_bank(bank: str, bic: str, text: str) -> bool:
    """True when this BIC cannot be the one of the bank whose code starts the account.

    When only the BIC is known, the page must hold one account and nothing else.
    """
    if bank in _BANKS:
        return bic in _KNOWN_BICS and _BANKS[bank] != bic
    return bic in _CODES and not _ANOTHER_ACCOUNT.search(text) and text.count("iban") <= len(_FR_IBAN.findall(text))


def check_bic(sheet: Sheet) -> Flag | None:
    """The BIC names the bank that holds the account, when it is printed next to it.

    Example:
        An IBAN at BNP Paribas (30004) with "BIC : AGRIFRPP" -> Flag(kind="bic_bank")
        "BIC : BNPAFRPP" with an IBAN at a bank we do not know -> the same
    """
    text = sheet.flat
    ibans, bics = _ibans(text), list(_FR_BIC.finditer(text))
    banks = {iban[4:9] for iban in ibans} | {"".join(match[1].split()) for match in _MASKED.finditer(text)}
    if not ibans or len(banks) != 1 or len({bic[1][:4] for bic in bics}) != 1 or _OTHER_BANK.search(text):
        return None                             # several accounts: which BIC is whose?
    if not _next_to_each_other(list(_FR_IBAN.finditer(text)), bics):
        return None
    bic = bics[0][1]
    if _is_of_another_bank(banks.pop(), bic[:4], text):
        return finding(CODE, "bic_bank", bic.upper(), sheet.page_of(bic))
    return None


def check_bic_country(sheet: Sheet) -> Flag | None:
    """The bank of the BIC is in the country of the IBAN printed next to it.

    Example:
        "IBAN : FR76 ...", "BIC : DERIDEFFXXX", a German bank -> Flag(kind="bic_country")
    """
    text = re.sub(r" {2,}", " ", "\n".join(sheet.pages))
    ibans, bics = list(_ANY_IBAN.finditer(text)), list(_ANY_BIC.finditer(text))
    if len({iban[1] for iban in ibans}) != 1 or len({bic[1] for bic in bics}) != 1 or _OTHER_BANK.search(text):
        return None
    countries = {ibans[0][1], bics[0][2]}
    if len(countries) == 1 or any(countries <= group for group in _SAME_BANKS) or not _next_to_each_other(ibans, bics):
        return None
    return finding(CODE, "bic_country", bics[0][1].upper(), sheet.page_of(bics[0][1]))


def check_letters_in_iban(sheet: Sheet) -> Flag | None:
    """An IBAN whose zeros are letters O: a person reads it, a payment check does not.

    Example:
        "FR03 3OO4 ..." that becomes valid with zeros -> Flag(kind="iban_letters")
    """
    for match in _FR_IBAN.finditer(sheet.flat):
        iban = "".join(match[0].split()).upper()
        fixed = iban[:4] + iban[4:].replace("O", "0")
        if fixed != iban and not validate_iban_checksum(iban) and validate_iban_checksum(fixed):
            return finding(CODE, "iban_letters", match[0].upper(), sheet.page_of(iban))
    return None


CHECKS = (check_rib, check_rib_key, check_bic, check_bic_country, check_letters_in_iban)
