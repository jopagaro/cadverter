// Built by openui/build.mjs from openui/library.mjs. Don’t edit: change those and rebuild.
export const root = "Stack";
export const schema = {
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "type": "object",
 "properties": {
  "Stack": {
   "$ref": "#/$defs/Stack"
  },
  "Verdict": {
   "$ref": "#/$defs/Verdict"
  },
  "Stats": {
   "$ref": "#/$defs/Stats"
  },
  "Stat": {
   "$ref": "#/$defs/Stat"
  },
  "Specs": {
   "$ref": "#/$defs/Specs"
  },
  "Spec": {
   "$ref": "#/$defs/Spec"
  },
  "Steps": {
   "$ref": "#/$defs/Steps"
  },
  "Step": {
   "$ref": "#/$defs/Step"
  },
  "Options": {
   "$ref": "#/$defs/Options"
  },
  "Option": {
   "$ref": "#/$defs/Option"
  },
  "Changes": {
   "$ref": "#/$defs/Changes"
  },
  "Change": {
   "$ref": "#/$defs/Change"
  },
  "Warning": {
   "$ref": "#/$defs/Warning"
  },
  "Assumptions": {
   "$ref": "#/$defs/Assumptions"
  },
  "FollowUps": {
   "$ref": "#/$defs/FollowUps"
  }
 },
 "required": [
  "Stack",
  "Verdict",
  "Stats",
  "Stat",
  "Specs",
  "Spec",
  "Steps",
  "Step",
  "Options",
  "Option",
  "Changes",
  "Change",
  "Warning",
  "Assumptions",
  "FollowUps"
 ],
 "additionalProperties": false,
 "$defs": {
  "Stack": {
   "type": "object",
   "properties": {
    "items": {
     "type": "array",
     "items": {
      "anyOf": [
       {
        "$ref": "#/$defs/Verdict"
       },
       {
        "$ref": "#/$defs/Stats"
       },
       {
        "$ref": "#/$defs/Specs"
       },
       {
        "$ref": "#/$defs/Steps"
       },
       {
        "$ref": "#/$defs/Options"
       },
       {
        "$ref": "#/$defs/Changes"
       },
       {
        "$ref": "#/$defs/Warning"
       },
       {
        "$ref": "#/$defs/Assumptions"
       },
       {
        "$ref": "#/$defs/FollowUps"
       }
      ]
     }
    }
   },
   "required": [
    "items"
   ],
   "additionalProperties": false,
   "id": "Stack",
   "description": "The block itself: its cards, top to bottom"
  },
  "Verdict": {
   "type": "object",
   "properties": {
    "answer": {
     "type": "string",
     "enum": [
      "yes",
      "no",
      "depends"
     ]
    },
    "headline": {
     "type": "string"
    },
    "reason": {
     "type": "string"
    }
   },
   "required": [
    "answer",
    "headline"
   ],
   "additionalProperties": false,
   "id": "Verdict",
   "description": "The answer to a yes-or-no question as a banner: \"yes\", \"no\" or \"depends\", a short headline, and one line of why"
  },
  "Stats": {
   "type": "object",
   "properties": {
    "items": {
     "type": "array",
     "items": {
      "$ref": "#/$defs/Stat"
     }
    }
   },
   "required": [
    "items"
   ],
   "additionalProperties": false,
   "id": "Stats",
   "description": "Two to four headline figures as large tiles"
  },
  "Stat": {
   "type": "object",
   "properties": {
    "label": {
     "type": "string"
    },
    "value": {
     "type": "string"
    },
    "unit": {
     "type": "string"
    },
    "note": {
     "type": "string"
    }
   },
   "required": [
    "label",
    "value"
   ],
   "additionalProperties": false,
   "id": "Stat",
   "description": "One headline figure: a label, the value as written (\"60 × 40 × 20\", \"124\"), its unit, an optional note"
  },
  "Specs": {
   "type": "object",
   "properties": {
    "title": {
     "type": "string"
    },
    "rows": {
     "type": "array",
     "items": {
      "$ref": "#/$defs/Spec"
     }
    }
   },
   "required": [
    "title",
    "rows"
   ],
   "additionalProperties": false,
   "id": "Specs",
   "description": "A card of values the user will look up or compare"
  },
  "Spec": {
   "type": "object",
   "properties": {
    "label": {
     "type": "string"
    },
    "value": {
     "type": "number"
    },
    "unit": {
     "type": "string"
    },
    "note": {
     "type": "string"
    },
    "targets": {
     "type": "array",
     "items": {
      "type": "string"
     }
    }
   },
   "required": [
    "label",
    "value",
    "unit"
   ],
   "additionalProperties": false,
   "id": "Spec",
   "description": "One value: what it is, the number, its unit, an optional short note (tolerance, count, \"through\"), and the feature or face IDs it belongs to so the user can click to see them"
  },
  "Steps": {
   "type": "object",
   "properties": {
    "title": {
     "type": "string"
    },
    "items": {
     "type": "array",
     "items": {
      "$ref": "#/$defs/Step"
     }
    }
   },
   "required": [
    "title",
    "items"
   ],
   "additionalProperties": false,
   "id": "Steps",
   "description": "An ordered process, numbered: machining setups, operations, assembly, inspection"
  },
  "Step": {
   "type": "object",
   "properties": {
    "title": {
     "type": "string"
    },
    "detail": {
     "type": "string"
    },
    "targets": {
     "type": "array",
     "items": {
      "type": "string"
     }
    }
   },
   "required": [
    "title"
   ],
   "additionalProperties": false,
   "id": "Step",
   "description": "One step: what to do, optional detail, and the IDs it works on"
  },
  "Options": {
   "type": "object",
   "properties": {
    "title": {
     "type": "string"
    },
    "items": {
     "type": "array",
     "items": {
      "$ref": "#/$defs/Option"
     }
    }
   },
   "required": [
    "title",
    "items"
   ],
   "additionalProperties": false,
   "id": "Options",
   "description": "Two or three alternatives side by side, at most one recommended"
  },
  "Option": {
   "type": "object",
   "properties": {
    "name": {
     "type": "string"
    },
    "summary": {
     "type": "string"
    },
    "pros": {
     "type": "array",
     "items": {
      "type": "string"
     }
    },
    "cons": {
     "type": "array",
     "items": {
      "type": "string"
     }
    },
    "recommended": {
     "type": "boolean"
    }
   },
   "required": [
    "name",
    "summary"
   ],
   "additionalProperties": false,
   "id": "Option",
   "description": "One alternative: its name, a one-line summary, short pros and cons, and whether you recommend it"
  },
  "Changes": {
   "type": "object",
   "properties": {
    "items": {
     "type": "array",
     "items": {
      "$ref": "#/$defs/Change"
     }
    }
   },
   "required": [
    "items"
   ],
   "additionalProperties": false,
   "id": "Changes",
   "description": "What a change to the part or drawing altered, before → after"
  },
  "Change": {
   "type": "object",
   "properties": {
    "what": {
     "type": "string"
    },
    "before": {
     "type": "string"
    },
    "after": {
     "type": "string"
    }
   },
   "required": [
    "what",
    "before",
    "after"
   ],
   "additionalProperties": false,
   "id": "Change",
   "description": "One thing a change altered: what, its value before, its value after"
  },
  "Warning": {
   "type": "object",
   "properties": {
    "title": {
     "type": "string"
    },
    "detail": {
     "type": "string"
    },
    "targets": {
     "type": "array",
     "items": {
      "type": "string"
     }
    }
   },
   "required": [
    "title",
    "detail"
   ],
   "additionalProperties": false,
   "id": "Warning",
   "description": "A problem the user should act on, with the IDs of what it concerns when there are any"
  },
  "Assumptions": {
   "type": "object",
   "properties": {
    "items": {
     "type": "array",
     "items": {
      "type": "string"
     }
    }
   },
   "required": [
    "items"
   ],
   "additionalProperties": false,
   "id": "Assumptions",
   "description": "Choices you made that the user didn’t specify, one short item each; the user can tap one to change it"
  },
  "FollowUps": {
   "type": "object",
   "properties": {
    "items": {
     "type": "array",
     "items": {
      "type": "string"
     }
    }
   },
   "required": [
    "items"
   ],
   "additionalProperties": false,
   "id": "FollowUps",
   "description": "Two or three things the user is likely to ask or request next, shown as buttons"
  }
 }
};
