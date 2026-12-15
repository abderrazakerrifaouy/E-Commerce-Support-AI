"""Grammaire JSON des contrats de génération de l'agent."""

import json

from lmformatenforcer import CharacterLevelParser, RegexParser
from lmformatenforcer.characterlevelparser import StringParser


class Alternatives(CharacterLevelParser):
    def __init__(self, parsers):
        self.parsers = parsers

    def get_allowed_characters(self):
        return frozenset().union(*(part.get_allowed_characters() for part in self.parsers))

    def add_character(self, char):
        choices = tuple(part.add_character(char) for part in self.parsers if char in part.get_allowed_characters())
        return choices[0] if len(choices) == 1 else Alternatives(choices)

    def can_end(self):
        return any(part.can_end() for part in self.parsers)


class OrderedParts(CharacterLevelParser):
    def __init__(self, parsers):
        self.parsers = parsers

    def get_allowed_characters(self):
        first = self.parsers[0]
        if not first.can_end():
            return first.get_allowed_characters()
        allowed = set()
        for part in self.parsers:
            allowed.update(part.get_allowed_characters())
            if not part.can_end():
                break
        return allowed

    def add_character(self, char):
        choices = []
        for index, part in enumerate(self.parsers):
            if char in part.get_allowed_characters():
                remaining = self.parsers[index + 1:]
                next_part = part.add_character(char)
                if next_part.can_end() and not next_part.get_allowed_characters():
                    continuation = remaining or (next_part,)
                else:
                    continuation = (next_part, *remaining)
                choices.append(continuation[0] if len(continuation) == 1 else OrderedParts(continuation))
            if not part.can_end():
                break
        return choices[0] if len(choices) == 1 else Alternatives(tuple(choices))

    def can_end(self):
        return all(part.can_end() for part in self.parsers)


class JsonText(CharacterLevelParser):
    """Chaîne JSON bornée avec au moins un caractère non blanc."""

    def __init__(self, alphabets, minimum, maximum, *, state="start", length=0, content=False):
        self.alphabets = alphabets
        self.minimum = minimum
        self.maximum = maximum
        self.state = state
        self.length = length
        self.content = content

    def get_allowed_characters(self):
        if self.state == "start":
            return '"'
        if self.state == "end":
            return ""
        if self.state == "escape":
            return '"\\/b' if self.length == self.maximum - 1 and not self.content else '"\\/bfnrt'
        can_close = self.length >= self.minimum and self.content
        if self.length < self.maximum:
            if self.length == self.maximum - 1 and not self.content:
                return self.alphabets[2]
            return self.alphabets[can_close]
        return '"' if can_close else ""

    def add_character(self, char):
        length, content = self.length, self.content
        if self.state == "start":
            state = "text"
        elif self.state == "escape":
            state = "text"
            length += 1
            content = content or not json.loads('"\\' + char + '"').isspace()
        elif char == "\\":
            state = "escape"
        elif char == '"':
            state = "end"
        else:
            state = "text"
            length += 1
            content = content or not char.isspace()
        return JsonText(self.alphabets, self.minimum, self.maximum, state=state, length=length, content=content)

    def can_end(self):
        return self.state == "end"

    def cache_key(self):
        return self.state, self.minimum, self.maximum, self.length, self.content


def json_grammar(schema, alphabet):
    """Compile le sous-ensemble employé par les décisions et les arguments Pydantic."""
    space = RegexParser(r"[ \t\r\n]?")
    text_alphabet = frozenset(char for char in alphabet if ord(char) >= 32 and char != '"') | {"\\"}
    alphabets = (text_alphabet, text_alphabet | {'"'}, frozenset(char for char in text_alphabet if not char.isspace()))

    def compile_value(spec):
        if "anyOf" in spec:
            return Alternatives(tuple(compile_value(branch) for branch in spec["anyOf"]))
        if "enum" in spec:
            return Alternatives(tuple(StringParser(json.dumps(value)) for value in spec["enum"]))
        if spec["type"] == "integer":
            return RegexParser(r"[1-9][0-9]{0,17}")
        if spec["type"] == "string":
            return JsonText(alphabets, spec["minLength"], spec["maxLength"])
        if spec["type"] != "object" or spec["additionalProperties"] or set(spec["required"]) != spec["properties"].keys():
            raise ValueError(f"Contrat de génération non pris en charge ({spec}).")
        parts = [StringParser("{"), space]
        for index, (key, value) in enumerate(spec["properties"].items()):
            if index:
                parts.extend((space, StringParser(","), space))
            parts.extend((StringParser(json.dumps(key)), space, StringParser(":"), space, compile_value(value)))
        parts.extend((space, StringParser("}")))
        return OrderedParts(tuple(parts))

    return compile_value(schema)
