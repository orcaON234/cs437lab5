from bitstring import Bits

def encode_callsign(callsign: str) -> str:
    """
    Encodes a 6-character WSPR callsign into hexadecimal.
    Rules:
      - Ch1: 0-9 (0-9), A-Z (10-35), space (36)
      - Ch2: 0-9 (0-9), A-Z (10-35) [no space]
      - Ch3: 0-9 (0-9) [digits only]
      - Ch4-Ch6: A-Z (0-25), space (26) [no digits]
    """
    if len(callsign) != 6:
        raise ValueError("Must be 6 characters")
    
    callsign = callsign.upper()
    vals = []

    for i, ch in enumerate(callsign):
        if i == 0:
            if '0' <= ch <= '9':
                vals.append(ord(ch) - ord('0'))
            elif 'A' <= ch <= 'Z':
                vals.append(ord(ch) - ord('A') + 10)
            elif ch == ' ':
                vals.append(36)
            else:
                raise ValueError(f"Invalid Ch1: '{ch}'")
        elif i == 1:
            if '0' <= ch <= '9':
                vals.append(ord(ch) - ord('0'))
            elif 'A' <= ch <= 'Z':
                vals.append(ord(ch) - ord('A') + 10)
            else:
                raise ValueError(f"Invalid Ch2 (cannot be space): '{ch}'")
        elif i == 2:
            if '0' <= ch <= '9':
                vals.append(ord(ch) - ord('0'))
            else:
                raise ValueError(f"Invalid Ch3 (must be a digit): '{ch}'")
        else:  # Ch4 - Ch6
            if 'A' <= ch <= 'Z':
                vals.append(ord(ch) - ord('A'))  
            elif ch == ' ':
                vals.append(26)                 
            else:
                raise ValueError(f"Invalid Ch{i+1} (cannot be a digit): '{ch}'")

    n = (((((vals[0] * 36 + vals[1]) * 10 + vals[2]) * 27 + vals[3]) * 27 + vals[4]) * 27 + vals[5])
    return f"{n:X}"


def encode_location_and_power(start_lat: float, start_lon: float,
                              pred_lat: float, pred_lon: float,
                              power_dbm: int = 30) -> str:
    """
    Encodes the relative fall-down location (15 bits) + power level (7 bits)
    into a 22-bit hexadecimal string.
    """

    lat_7bits = Bits(p4binary=abs(pred_lat - start_lat)).bin[1:]
    lon_7bits = Bits(p4binary=abs(pred_lon - start_lon)).bin[1:]

  
    loc_15bits = "0" + lat_7bits + lon_7bits

    
    power_7bits = f"{power_dbm:07b}"
    full_22bits = loc_15bits + power_7bits


    return f"{int(full_22bits, 2):06X}"


if __name__ == "__main__":
    
    assert encode_callsign("WB1UI ") == "DA57753"

    MY_CALLSIGN = "437OMD"   # Must be 6 chars (e.g., pad with trailing space if 5 chars)
    START_LAT, START_LON = 40.1164,-88.2354   # First row of gps_data.csv
    PRED_LAT, PRED_LON = 42.041320, -87.494398     # Output from Step 1b

    callsign_hex = encode_callsign(MY_CALLSIGN)
    loc_power_hex = encode_location_and_power(START_LAT, START_LON, PRED_LAT, PRED_LON, power_dbm=30)

    print(f"Callsign: {MY_CALLSIGN!r} -> Hex: {callsign_hex}")
    print(f"Predicted Location: ({PRED_LAT:.6f}, {PRED_LON:.6f})")
    print(f"Location + 30 dBm Power -> Hex: {loc_power_hex}")